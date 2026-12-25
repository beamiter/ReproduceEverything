using Random: Xoshiro

@testset "Return-based reset windows" begin
    # Reference values from upstream ReturnSampler.record (single environment,
    # two updates). Global zero-based frames are 1, 2, 22, 24, 28, 29.
    s = SVM.ReturnSampler([24, 24]; gamma=0.75, horizon=6, memory=2,
                          steepness=4, max_step_reward=2)
    @test s.probabilities == fill(0.2, 5)
    function window!(s)
        @test isnothing(SVM.record_step!(s, 1, 2, 1))
        @test isnothing(SVM.record_step!(s, 1, 3, 0.5; terminated=true))
        @test isnothing(SVM.record_step!(s, 1, 23, 2; clip_end=true))
        @test isnothing(SVM.record_step!(s, 2, 1, 1.25; timed_out=true))
        @test isnothing(SVM.record_step!(s, 2, 5, 0))
        return SVM.record_step!(s, 2, 6, 1)
    end
    @test window!(s) ≈ [0.54437876, 0.11018422, 0.11837090, 0.11688194, 0.11018422] atol=2e-7
    @test s.count == [1, 0, 3, 1, 0]
    @test s.value ≈ [0.11718750, 1, 0.85416669, 0.875, 1] atol=2e-7
    @test window!(s) ≈ [0.53635901, 0.10995380, 0.12382463, 0.11990879, 0.10995380] atol=2e-7
    @test s.count == [2, 0, 5, 2, 0]
    @test s.value ≈ [0.1171875, 1, 0.78361982, 0.828125, 1] atol=2e-7
end

@testset "Reset distribution and frame bounds" begin
    rng = Xoshiro(19)
    s = SVM.ReturnSampler([12, 2, 26]; memory=1)
    p = SVM.record_return!(s, 1, 1, 0)
    @test sum(p) ≈ 1
    @test p[1] ≈ 0.6 atol=1e-8
    @test minimum(p) >= 0.5 / 5
    effort = copy(s.effort)
    samples = [SVM.sample_start(rng, s) for _ in 1:5000]
    @test all(1 <= t < (12, 2, 26)[c] for (c, t) in samples)
    @test 0.55 < count(x -> x[1] == 1 && x[2] <= 7, samples) / 5000 < 0.65
    @test s.effort == effort  # draws do not themselves train the sampler
    SVM.record_return!(s, 1, 1, 1)
    SVM.record_return!(s, 1, 1, 1)
    @test s.value[1] == 0.75
    @test SVM.sample_start(rng, SVM.ReturnSampler([2])) == (1, 1)
    @test_throws ArgumentError SVM.ReturnSampler([1])
    @test_throws ArgumentError SVM.ReturnSampler([8]; gamma=1)
    @test_throws ArgumentError SVM.ReturnSampler([8]; explore=0.8, keep=0.2)
    @test_throws ArgumentError SVM.record_return!(s, 1, 0, 0)
    @test_throws ArgumentError SVM.record_step!(s, 2, 3, 0)
    @test_throws ArgumentError SVM.record_step!(s, 1, 5, NaN)
end
