@testset "Imagined clearance and feasible starts" begin
    # One hidden channel responds to all three angle features. Both branches
    # are active near q=0, making an offline test independent of model files.
    function gap_probe(n, joint; bias=0f0)
        w = zeros(Float32, 1, 3n)
        w[1, [joint, n+joint, 2n+joint]] .= (1, 0.4, -0.3)
        weights = (w, fill(2f0,1,1), fill(2f0,1,1), ones(Float32,1,1))
        biases = (Float32[0.3], Float32[0], Float32[0], Float32[bias])
        MimicNow._GapNet(fill(-1f0,n), fill(2f0,n), weights, biases)
    end
    model = ClearanceModel(gap_probe(12, 1), gap_probe(29, 25), ones(Float32, 12))
    q = zeros(Float64, 29)
    result = clearance_cost(model, q)
    @test leg_gap(model, q) == result.gap == 0
    @test result.leg ≈ 0.1f0
    @test result.body ≈ 0.01f0
    @test result.cost == result.leg + result.body
    @test findall(!iszero, result.gradient) == [1, 25]

    q[1], q[25] = 0.11, 0.07
    r = clearance_cost(model, q)
    @test r.gradient[1] < 0 && r.gradient[25] < 0
    for j in eachindex(q)
        step = zeros(29)
        step[j] = 1e-3
        fd = (clearance_cost(model, q+step).cost - clearance_cost(model, q-step).cost) / 2e-3
        @test r.gradient[j] ≈ fd atol=1e-5
    end
    # Reference gaps are detached, then clamped to [floor, margin].
    ref = copy(q)
    ref[25] = 0.10
    @test 0 < clearance_cost(model, q, ref; body_floor=0).body < r.body
    @test clearance_cost(model, q, q; body_floor=0).body == 0
    @test clearance_cost(model, q, q; body_floor=0).gradient[25] ≈ r.gradient[25]

    original = copy(q)
    @test separate_legs!(model, q)
    @test leg_gap(model, q) >= 0.01f0
    @test q[13:end] == original[13:end]
    @test !separate_legs!(model, q)
    blocked = ClearanceModel(model.leg, model.body, fill(0.05f0, 12))
    @test separate_legs!(blocked, original)
    @test original[1] == 0.05f0

    saturated = ClearanceModel(gap_probe(12, 1; bias=-4), gap_probe(29, 1; bias=-4), model.leg_hi)
    capped = clearance_cost(saturated, zeros(29))
    @test capped.cost ≈ 0.33f0
    @test iszero(capped.gradient)
    @test_throws DimensionMismatch leg_gap(model, zeros(12))
    @test_throws ArgumentError separate_legs!(model, fill(NaN, 29))
    @test_throws ArgumentError separate_legs!(model, q; steps=0)
    @test_throws ArgumentError clearance_cost(model, q; leg_margin=0)
    @test_throws ArgumentError clearance_cost(model, q; body_floor=0.04)
    mktempdir() do dir
        write(joinpath(dir, "leg_gap_net.pt"), "bad checkpoint")
        @test_throws ArgumentError load_clearance(dir)
    end
end

if !isempty(get(ENV, "MIMICNOW_CLEARANCE", ""))
    @testset "Official G1 clearance networks" begin
        model = load_clearance(ENV["MIMICNOW_CLEARANCE"])
        @test length(model.body.biases[4]) == 287
        q = copy(DEFAULT_Q)
        @test leg_gap(model, q) ≈ 0.10008184f0 atol=2e-6
        @test !separate_legs!(model, q)
        @test q == DEFAULT_Q

        # PyTorch CPU, upstream 5b88138, default costs and LegSeparator.
        q[2], q[8], q[17] = -0.21, 0.21, -0.08
        result = clearance_cost(model, q, DEFAULT_Q)
        @test result.gap ≈ -0.01725428f0 atol=2e-6
        @test result.leg ≈ 0.13450857f0 atol=2e-6
        @test result.body ≈ 0.01921350f0 atol=2e-6
        @test result.gradient[[2, 3, 8, 17]] ≈ Float32[-1.0556996, 0.5754328, 1.0398295,
                                                          -0.1782212] atol=4e-6
        orig = copy(q)
        @test separate_legs!(model, q)
        @test leg_gap(model, q) ≈ 0.012f0 atol=2e-6
        @test q[[2, 3, 8, 9]] ≈ Float32[-0.18064706, -0.01610211, 0.181032, 0.01617887] atol=2e-6
        @test q[13:end] == orig[13:end]
    end
end
