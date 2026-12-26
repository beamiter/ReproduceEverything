# ACT_VISION_SAMPLES=200 julia --project=. test/localize.jl uses live camera seeds 3000:3199.
using BimanualACT, Test

@testset "Top-view reset localization" begin
    @test_throws DimensionMismatch locate_cube(zeros(UInt8,3,480,640))
    rgb = fill(UInt8(90),3,640,480)
    @test_throws ArgumentError locate_cube(rgb)
    rgb[1,350:353,270:273] .= 255
    @test_throws ArgumentError locate_cube(rgb)
    rgb[1,350:373,270:293] .= 255
    @test_throws ArgumentError locate_cube(rgb)

    # Independently rasterize the top face, including four subpixel samples,
    # at the spawn limits. Isolated red speckles should not affect the result.
    for x in (0.0,0.1,0.2), y in (0.4,0.5,0.6)
        fill!(rgb, 42)
        scale = (480/2)/tan(deg2rad(39))/(0.8-0.07)
        u,v = 320+x*scale,240+(0.6-y)*scale
        for j in floor(Int,v)-9:ceil(Int,v)+9, i in floor(Int,u)-9:ceil(Int,u)+9
            samples = ((1,3),(3,7),(5,1),(7,5))
            cover = count(samples) do (a,b)
                abs(i-1+a/8-u) < scale*0.02 && abs(j-1+b/8-v) < scale*0.02
            end
            rgb[1,i,j] += cover*50
        end
        rgb[1,330,290] = 255
        rgb[1,390,275] = 255
        x̂,ŷ = locate_cube(rgb)
        @test hypot(x̂-x,ŷ-y) < 0.0005
        @test 0 <= x̂ <= 0.2 && 0.4 <= ŷ <= 0.6
    end

    n = parse(Int,get(ENV,"ACT_VISION_SAMPLES","0"))
    if n > 0 || get(ENV,"ACT_REQUIRE_FULL","0") == "1"
        seeds = n > 0 ? (3000:2999+n) : (3000,3031,3128,3136)
        World() do env
            errors = map(seeds) do seed
                reset!(env,seed)
                x,y = locate_cube(camera(env))
                q = pose(env)
                (x-q[17],y-q[18])
            end
            mm = map(d -> 1000*hypot(d...),errors)
            max_axis_mm = 1000*maximum(d -> max(abs.(d)...),errors)
            @info "Reset localization" n=length(mm) mean_mm=sum(mm)/length(mm) worst_mm=maximum(mm) max_axis_mm
            @test maximum(mm) < 2
        end
    end
end
