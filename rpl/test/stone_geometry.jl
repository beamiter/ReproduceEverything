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

@testset "Neighboring stone tiles and one-metre transitions" begin
    terrain = R.Terrain(:stepping_stones_columns;neighbors=true,
                        rng=MersenneTwister(25),difficulty=0.2)
    z = terrain.heights
    @test size(z) == size(terrain.vertices) == (520,160)
    pits = [minimum(view(z,i:i+159,:)) for i in (1,181,361)]
    @test allunique(pits)
    s = R.Simulator(ENV["RPL_ROOT"];terrain)
    try
        # Compare physical support with the reward's independent triangle
        # intersection. Offset the ankle so the middle sole probe is at x.
        edge(x,y) = R._foot_edge(terrain,R._Point3(x-0.025,y,0),I)
        function support(x,y,h)
            @test terrain_ray_height(s,x,y) ≈ h atol=1e-7
            @test R._mesh_ground(terrain,x,y) ≈ h atol=1e-7
        end
        for (i,center) in enumerate((-9.,0.,9.))
            support(center,0.,0.)
            @test !edge(center,0.)
            # A stone in the positive-x lane and a pit away from both lanes.
            support(center+1.125,0.175,z[81+180*(i-1)+23,85])
            support(center+2.2,1.5,pits[i])
            @test edge(center+2.2,1.5)
        end
        # Away from the lanes each 20-sample transition has 19 supported
        # cells. Probe both sides of all four walls, including the 5 cm
        # mixed cells where the raw height sample can still be a deck.
        for (i,left) in enumerate((-5.,4.))
            right = left+0.95
            support(left-0.01,1.5,pits[i])
            support(left+0.01,1.5,0.)
            support(right-0.01,1.5,0.)
            support(right+0.01,1.5,pits[i+1])
            @test edge(left,1.5) && edge(right,1.5)
            @test !edge(left+0.5,1.5)
        end
        @test isnothing(terrain_ray_height(s,-13.01,0.))
        @test isnothing(terrain_ray_height(s,12.96,0.))
    finally
        close(s)
    end
end

@testset "Single collision box under the spawn platform" begin
    # Seed 229 used to trap a toe at x = -0.5 between two coplanar boxes.
    # A vertical ray cannot detect their internal side walls.
    t = R.Terrain(:stepping_stones_columns;neighbors=true,
                  rng=MersenneTwister(229),difficulty=0.6)
    supports = Vector{Float64}[]
    overlaps(lo,hi) = lo < 0.95-1e-9 && hi > -1+1e-9
    for g in eachmatch(r"<geom\b[^>]*>",R._stone_geometry(t))
        x,y,z = parse.(Float64,split(R._mjattr(g.match,"pos")))
        w,d,h = parse.(Float64,split(R._mjattr(g.match,"size")))
        z+h > -0.15 || continue
        overlaps(x-w,x+w) && overlaps(y-d,y+d) || continue
        @test R._mjattr(g.match,"type") == "box"
        push!(supports,[x-w,x+w,y-d,y+d,z+h])
    end
    @test length(supports) == 1 && only(supports) ≈ [-1,0.95,-1,0.95,0]
end
