@testset "Terrain probe geometry" begin
    box = [0.,0,1, 1,0,0,0, 2,2,2]
    d, normal = SVM._probe_surface([1.3,1.4,1.0], [box])
    @test d ≈ 0.5
    @test normal ≈ [0.6,0.8,0.0]
    # Inside, the nearest face supplies the normal. Equal distances favor x.
    d, normal = SVM._probe_surface([0.,0.,1.], [box])
    @test d == -1
    @test normal == [1,0,0]
    d, normal = SVM._probe_surface([-0.75,0.,1.], [box])
    @test d == -0.25
    @test normal == [-1,0,0]
    rotated = [0,0,1, sqrt(0.5),0,0,sqrt(0.5), 1,2,2]
    d, normal = SVM._probe_surface([0.,0.8,1.], [rotated, box])
    @test d ≈ -0.2
    @test normal ≈ [0,1,0]
    d, normal = SVM._probe_surface([0.,0.8,1.], [rotated])
    @test d ≈ 0.3
    @test normal ≈ [0,1,0]
    d, normal = SVM._probe_surface([2.,2.,0.1], [box])
    @test d == 0.1
    @test normal == [0,0,1]

    points = SVM._ProbePoint[]
    SVM._add_probe!(points, 1, SVM.SVector(1.0,0,1), 0.02)
    SVM._add_probe!(points, 1, SVM.SVector(1.01,0,1), 0.05)
    SVM._add_probe!(points, 2, SVM.SVector(1.01,0,1), 0.02)
    @test length(points) == 2
    @test points[1].center == [1.,0,1]
    @test points[1].radius == 0.05

    # The probe on body 2 sees +x in world coordinates. In the root frame
    # rotated by +90° about z this becomes -y, faded by half at half reach.
    points = [SVM._ProbePoint(2, SVM.SVector(x,0,1), 0.125) for x in (1.25, 3.0, 0.5)]
    probe = TerrainProbe(points, 1, 0.25, 3, 12)
    rot = hcat([0.,-1,0, 1,0,0, 0,0,1], [1.,0,0, 0,1,0, 0,0,1])
    f = SVM._probe_features(probe, zeros(3,2), rot, [box])
    @test f == Float32[0.5,1,-1, 0,-0.5,0, 0,0,0, 0,-1,0]
end

if isfile(joinpath(SVM.asset_root(), "model.mjb"))
    @testset "G1 terrain probes" begin
        sim = Simulator()
        try
            @test_throws ArgumentError TerrainProbe(sim; reach=0)
            probe = TerrainProbe(sim)
            @test (probe.num_points, probe.dim) == (48, 192)
            cases = SVM.JSON3.read(read(joinpath(SVM.asset_root(), "parity.json"))).cases
            # Official _probe_points / nearest_box / signed_distance on the
            # exported MuJoCo poses. Check a foot and a hand, then a root-frame normal.
            expected = [(0.0059297,1.0,-0.0449363,0.0,0.9930542),
                        (0.1176160,0.9897261,-0.4757181,-0.1231129,0.7328964)]
            for (case, ref) in zip(cases, expected)
                reset!(sim, case.qpos, case.qvel, case.boxes)
                features = probe_features(probe, sim)
                @test features isa Vector{Float32}
                @test length(features) == 192
                @test all(x -> -1 <= x <= 1, features)
                @test features[[10,48,76,77,78]] ≈ collect(ref) atol=1e-5
            end
        finally
            close(sim)
        end
        @test_throws ArgumentError TerrainProbe(sim)
    end
end

if isfile(joinpath(SVM.asset_root(), "model.mjb"))
    @testset "Differentiable terrain features" begin
        sim = Simulator()
        try
            probe = TerrainProbe(sim)
            cases = SVM.JSON3.read(read(joinpath(SVM.asset_root(), "parity.json"))).cases
            states = stack([Float64[c.qpos; c.qvel] for c in cases[1:2]])
            terrains = [Vector{Float64}.(c.boxes) for c in cases[1:2]]
            y = SVM.terrain_features(sim, probe, states, terrains)
            @test y isa Matrix{Float32} && size(y) == (192,2)
            for i in 1:2
                reset!(sim, cases[i].qpos, cases[i].qvel, terrains[i])
                @test y[:,i] ≈ probe_features(probe, sim)
            end
            @test_throws DimensionMismatch SVM.terrain_features(sim, probe, states, terrains[1:1])
            saved = sim_state(sim)
            # Place the pelvis near a box edge so the surface normal changes
            # with the point. The second sample also tests articulated feet.
            x, y0, z = states[1:3,1]
            terrains[1] = [[x-0.61,y0-0.58,z-0.12,1.,0,0,0,1,1,0.5]]
            states[4:7,:] .*= 1.32
            weights = zeros(192,2)
            weights[[1,49,50,51],1] = [0.3,-0.4,0.8,0.2]
            weights[[7,10,67,68,69,76,77,78],2] = [0.6,-0.3,-0.7,0.2,0.8,0.4,-0.2,0.4]
            loss(x) = sum(weights .* SVM.terrain_features(sim, probe, x, terrains))
            g = only(SVM.Zygote.gradient(loss, states))
            @test all(iszero, g[37:end,:])
            @test maximum(abs, g[8:13,2]) > 0.01
            @test maximum(abs, sum(states[4:7,:] .* g[4:7,:]; dims=1)) < 1e-6
            # Central differences of the weighted output test both the
            # geometry derivative and conversion of local angular velocity.
            h = 1e-4
            for j in 1:2, i in 1:13
                plus, minus = copy(states), copy(states)
                plus[i,j] += h
                minus[i,j] -= h
                approx = (loss(plus) - loss(minus)) / (2h)
                @test g[i,j] ≈ approx atol=0.002
            end
            @test sim_state(sim) == saved
        finally
            close(sim)
        end
    end
end
