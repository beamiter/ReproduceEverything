@testset "Stepping stone surfaces, gaps and randomized friction" begin
    root = ENV["RPL_ROOT"]
    kind = :stepping_stones_columns
    terrain = R.Terrain(kind;rng=MersenneTwister(25),difficulty=0.2)
    z = copy(terrain.heights)
    pit = minimum(z)
    robot,scene = R._scene(root,terrain)
    @test terrain.heights == z
    @test !occursin("<hfield",scene)
    @test 1 < count("name=\"rpl_stone_",scene) < 200

    # A single random draw covers all stones and the pit floor. Match
    # the reference one-geom scene, including subsequent RNG state.
    for preset in (:distill,:expert)
        rng = Xoshiro(37)
        reference = copy(rng)
        plane = """<geom type="plane" group="2"/>"""
        _,single = R.training_xml(robot,plane,kind;preset,rng=reference)
        _,multiple = R.training_xml(robot,scene,kind;preset,rng)
        geoms = [m.match for m in eachmatch(r"<geom\b[^>]*>",multiple)]
        friction = R._mjattr(single,"friction")
        @test rand(rng) == rand(reference)
        @test !isempty(friction) && !isempty(geoms)
        @test all(g -> R._mjattr(g,"friction") == friction,geoms)
        @test all(g -> R._mjattr(g,"priority") == "1" && R._mjattr(g,"solref") == "0.01 1",geoms)
    end

    s = R.Simulator(root;terrain)
    try
        ray(x,y) = terrain_ray_height(s,x,y)
        @test ray(0,0) ≈ 0 atol=1e-7
        @test ray(-0.99,0.8) ≈ 0 atol=1e-7
        # On the +x lane these two blocks span [1.0,1.3] and [1.5,1.8].
        # The intervening row of pits must have vertical edges, no ramp.
        @test ray(1.299,0.125) ≈ z[107,84] atol=1e-7
        @test ray(1.301,0.125) ≈ pit atol=1e-7
        @test ray(1.499,0.125) ≈ pit atol=1e-7
        @test ray(1.501,0.125) ≈ z[111,84] atol=1e-7
        @test ray(-3.99,-3.99) ≈ pit atol=1e-7
        @test ray(3.94,3.94) ≈ pit atol=1e-7
        @test isnothing(ray(-4.01,0)) && isnothing(ray(0,3.96))

        # Check both lanes, their height transitions and the platform
        # against the original sample grid, independent of box merging.
        function error_at(i,j,u,v)
            corners = @view z[i:i+1,j:j+1]
            expected = minimum(corners)==pit ? pit : z[i+(u>0.5),j+(v>0.5)]
            actual = ray((i-81+u)*0.05,(j-81+v)*0.05)
            return abs(expected-actual)
        end
        @test maximum(error_at(i,j,u,v) for i in 1:3:159, j in 2:4:159,
                      u in (0.25,0.75), v in (0.25,0.75)) < 1e-7

        if R._contact_abi(s)
            # Slight vertical overshoot at impact can put the centers of
            # the 5 mm sole spheres below the surface. The platform must
            # continue pushing up as the foot rebounds, with no adhesion.
            for (x,y) in ((0.,0.),(0.015,0.025),(0.01,0.04))
                vertical = Float64[]
                for h in (0.780,0.775,0.770)
                    R.reset_sim!(s;position=(x,y,h))
                    push!(vertical,sum(R.foot_forces(s)[3,:]))
                end
                @test minimum(vertical)>0 && all(diff(vertical) .> 0)
                q = R._qv(s)
                q[39] = 0.5
                R._set_state!(s,q,6)
                R._forward!(s)
                @test all(R.foot_forces(s)[3,:] .>= 0)
            end
        end
    finally
        close(s)
    end
end
