using Test
include("drive_lab.jl")

@testset "Offline drive lab" begin
    data = DriveLab.examples()
    @test length(data.scenes) == 3
    @test length(data.profile) == 8 * data.hz+1
    @test all(s -> s[2] > 0, data.profile)
    @test last(data.profile) ≈ [40.,2.,0.]
    @test data.metrics.rms_velocity > 40/8
    @test data.metrics.rms_jerk ≈ sqrt(12/7)
    for scene in data.scenes
        @test scene.max_position < 1e-8
        @test scene.max_heading < 1e-9
        @test scene.calls > 0
        @test length(scene.path) == length(data.profile)
        @test length(scene.estimates) == length(data.periods)
        @test first(scene.path) == zeros(3)
        # Independently check each arc against the turning circle and
        # each displayed heading against the accumulated signed distance.
        for k in 1:length(scene.path)-1
            x, y, θ = scene.path[k]
            x1, y1, θ1 = scene.path[k+1]
            ds = data.profile[k+1][1] - data.profile[k][1]
            κ = tan(scene.angles[cld(k,data.hz)]) / data.wheelbase
            @test θ1 ≈ θ + κ*ds atol=1e-13
            if iszero(κ)
                @test [x1-x,y1-y] ≈ ds .* [cos(θ),sin(θ)] atol=1e-13
            else
                @test [x1-x,y1-y] ≈ [sin(θ1)-sin(θ),cos(θ)-cos(θ1)] ./ κ atol=1e-13
            end
        end
        errors = Float64[]
        for (dt,path) in zip(data.periods,scene.estimates)
            @test length(path) == length(scene.path)
            @test first(path) == first(scene.path)
            stride = round(Int,dt*data.hz)
            for k in 1:stride:length(path)-1
                x, y, θ = path[k]
                δ = scene.angles[cld(k,data.hz)]
                d = dt * data.profile[k][2]
                @test path[k+stride] ≈ [x+d*cos(θ), y+d*sin(θ), θ+d*tan(δ)/data.wheelbase]
                if stride > 1
                    @test path[k+1] ≈ path[k] + (path[k+stride]-path[k])/stride
                end
            end
            push!(errors, maximum(hypot(a[1]-b[1],a[2]-b[2]) for (a,b) in zip(path,scene.path)))
        end
        @test all(diff(errors) .< 0)
        @test last(errors) < 0.07 * first(errors)
    end
    # The hairpin consists of equal straights and a half-circle.
    tr = DriveLab.route()
    diameter = 2*(tr.knots[6].p-tr.knots[4].p)/π
    @test last(data.scenes[3].path) ≈ [0,diameter,π]
    mktempdir() do dir
        target = joinpath(dir, "lab.html")
        @test DriveLab.export_lab(target,data) == target
        html = read(target,String)
        @test occursin(sprint(DriveLab.json,data),html)
        @test !occursin("__JULIAFUN_DRIVE_DATA__",html)
        @test !occursin(r"<(?:script|link|img)[^>]*\s(?:src|href)=",html)
        @test_throws ErrorException DriveLab.run([target])
        @test_throws ErrorException DriveLab.export_lab(target,data)
        @test read(target,String) == html
    end
end
