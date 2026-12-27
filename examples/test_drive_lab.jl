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
    tr = DriveLab.route()
    @test length(data.rolling) == length(data.profile)
    @test first(data.rolling) == zeros(3)
    for i in 0:length(data.rolling)-1
        t = i/data.hz
        ref = DriveLab.motion_metrics(tr; t_start=t-1, t_stop=t)
        @test data.rolling[i+1] == [ref.rms_velocity, ref.rms_acceleration, ref.rms_jerk]
    end
    @test issorted(data.biases) && data.biases == -reverse(data.biases)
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
        # One perturbation affects all eight commands. Check the
        # propagated analytic derivative against two full fresh drives.
        @test length(scene.sensitivity) == length(scene.path)
        @test length(scene.offsets) == length(data.biases)
        h = 1e-6
        plus = DriveLab.offset_path(tr, scene.angles, h)
        minus = DriveLab.offset_path(tr, scene.angles, -h)
        @test all(eachindex(scene.path)) do k
            isapprox(scene.sensitivity[k], (plus[k]-minus[k])/(2h); atol=1e-7, rtol=1e-9)
        end
        residuals = Float64[]
        @test length(scene.trims) == length(data.biases)
        @test length(scene.recovery) == length(data.biases)
        @test data.delays == [1,2,3,4]
        for (degrees, runs) in zip(data.biases, scene.recovery)
            offset = deg2rad(degrees)
            commands = DriveLab.sampled_controls(tr, scene.angles, offset)
            @test length(runs) == length(data.delays)
            for (delay, run) in zip(data.delays, runs)
                @test length(run.trims) == length(scene.angles)
                @test all(iszero, run.trims[1:delay])
                @test maximum(abs, run.trims) <= deg2rad(6.)
                cancel = [i <= delay ? 0. : -offset for i in eachindex(scene.angles)]
                simple = DriveLab.offset_path(tr, scene.angles + cancel, offset)
                actual = DriveLab.offset_path(tr, scene.angles + run.trims, offset)
                @test actual[1:delay*data.hz+1] == simple[1:delay*data.hz+1]
                @test length(run.tail) == length(actual)-delay*data.hz-1
                @test all(isapprox(p,actual[k+delay*data.hz+1]; atol=1e-11)
                          for (k,p) in enumerate(run.tail))
                rms(path) = sqrt(sum(hypot((path[k]-scene.path[k])[1:2]...)^2
                                     for k in 2:length(path)) / (length(path)-1))
                @test run.cancel_rms ≈ rms(simple) atol=1e-11
                @test run.rms ≈ rms(actual) atol=1e-11
                @test 0 < run.rms < run.cancel_rms
                @test 1 <= run.evaluations <= 80
                @test 0 <= run.projected_gradient < 1e-5
                # No feasible single-command nudge of 0.1° should lower
                # the RMS. Evaluate the arcs independently of the optimizer.
                for i in delay+1:length(run.trims), direction in (-1, 1)
                    candidate = copy(run.trims)
                    candidate[i] += deg2rad(0.1 * direction)
                    abs(candidate[i]) > deg2rad(6.) && continue
                    shifted = DriveLab.offset_path(tr, scene.angles + candidate, offset)
                    @test rms(shifted) >= run.rms - 1e-11
                end
            end
            # Verify the reduction from 320 frame-level derivatives to
            # eight shared steering commands by independent perturbations.
            u = runs[2].trims
            trial = DriveLab.track(commands, u, scene.path)
            g = DriveLab.tracking_gradient(trial, scene.path, similar(trial.path), similar(commands))
            for i in eachindex(u)
                delta = zeros(length(u))
                delta[i] = h
                hi = DriveLab.track(commands, u + delta, scene.path).loss
                lo = DriveLab.track(commands, u - delta, scene.path).loss
                @test g[i] ≈ (hi-lo)/(2h) atol=2e-7 rtol=1e-7
            end
        end
        for (degrees, biased, trials) in zip(data.biases, scene.offsets, scene.trims)
            @test length(biased) == length(scene.path)
            @test first(biased) == zeros(3)
            # Independent yaw integral over the eight physical phases.
            ε = deg2rad(degrees)
            yaw = sum((tr.knots[i+1].p-tr.knots[i].p)*tan(δ+ε)/data.wheelbase
                      for (i,δ) in enumerate(scene.angles))
            @test last(biased)[3] ≈ yaw atol=1e-12
            push!(residuals, maximum(eachindex(biased)) do k
                d = biased[k] - (scene.path[k] + ε*scene.sensitivity[k])
                hypot(d[1],d[2])
            end)
            # Perturb one physical second at a time, holding the bias on
            # all eight commands. Check the bounded linear fit independently
            # of the reverse sweep and re-integrate all 320 display steps.
            @test length(trials) == length(scene.angles)
            ex, ey = last(biased) - last(scene.path)
            @test minimum(t.error for t in trials) < hypot(ex, ey)
            for (i, trial) in enumerate(trials)
                function drive(change)
                    angles = copy(scene.angles)
                    angles[i] += change
                    DriveLab.offset_path(tr, angles, ε)
                end
                jx, jy = (last(drive(h)) - last(drive(-h))) / (2h)
                fit = -(ex*jx + ey*jy) / (jx^2 + jy^2)
                @test trial.trim ≈ clamp(fit, -deg2rad(6.), deg2rad(6.)) atol=1e-8
                @test abs(trial.trim) <= deg2rad(6.)
                corrected = drive(trial.trim)
                @test length(trial.arc) == data.hz
                @test all(isapprox(p, corrected[(i-1)*data.hz+k+1]; atol=1e-11)
                          for (k,p) in enumerate(trial.arc))
                dx, dy = last(corrected) - last(scene.path)
                @test trial.error ≈ hypot(dx, dy) atol=1e-11
            end
        end
        for (a,b,c) in (residuals[3:-1:1], residuals[4:6])
            @test 0 < a < b < c
            @test 3.5 < b/a < 4.5 && 3.5 < c/b < 4.5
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
