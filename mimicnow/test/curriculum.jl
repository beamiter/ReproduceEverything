using Random

@testset "World-model exams and recent flags" begin
    @test termination_margin(-0.1, -0.8) == 1
    @test termination_margin(0.3, 0.2) == 1.2
    c = Curriculum([11, 11, 6]; names=["turn", "turn_M", "walk"], bin_frames=5, warmup=0)
    @test c.clip == [1,1,2,2,3]
    @test c.twin == [3,4,1,2,5]
    @test_throws ArgumentError Curriculum([1])
    @test_throws ArgumentError Curriculum([3]; review_share=0.9)
    @test_throws DimensionMismatch screen_clips!(c, [zeros(10),zeros(10),zeros(4)])
    ms = [zeros(10), zeros(10), fill(0.6,5)]
    ms[1][5] = 0.45
    rms = [zeros(10), zeros(10), zeros(5)]
    rms[1][2], rms[1][5] = 0.3, 0.05
    report = screen_clips!(c, ms; body_errors=rms)
    @test report.peak_frame == [6,1,2]
    @test report.bin_peak == [0,0.45,0,0,0.6]
    @test report.body_peak == [0.05,0,0]
    @test report.score ≈ [0.65,0,0.6]
    @test report.failed == [true,false,false]
    @test review_posterior(c).bins == [2,4]
    @test segment_hazards(c) ≈ [0,0,0,0,0.04]
    @test sum(review_posterior(c).falls) == 0
    for i in 1:3
        screen_clips!(c, [zeros(10),zeros(10),zeros(5)])
        @test review_posterior(c).bins == (i < 3 ? [2,4] : Int[])
    end
    # A failed piece does not prevent a later piece (including run-up)
    # from discovering another difficult bin.
    pieces = []
    report = screen_clips!(c; segment=6, runup=2, exam=false) do i, lo, hi
        push!(pieces, (i,lo,hi))
        (i == 1 && lo == 1 ? [1.0,1.1] : fill(0.75,hi-lo), nothing)
    end
    @test pieces == [(1,1,6),(1,5,11),(2,1,6),(2,5,11),(3,1,6)]
    @test report.risk == [1,0.75,0.75]
    @test report.peak_frame == [2,2,2]
    @test isempty(review_posterior(c).bins)
    @test segment_hazards(c)[1:2] == segment_hazards(c)[3:4]
    @test_throws ArgumentError screen_clips!(Curriculum([2]), [[NaN]])
end

@testset "Simulator evidence and Thompson sampling" begin
    rng = Xoshiro(55)
    c = Curriculum([11,11]; bin_frames=5, review_capacity=1, warmup=0,
                   review_share=1, reverse_share=0)
    screen_clips!(c, [ones(10),ones(10)])
    @test observe_step!(c,1,1,1.01; from_start=false)
    @test !observe_step!(c,2,1,1.0; from_start=false)
    @test !observe_step!(c,2,1,0.4)
    p = review_posterior(c)
    @test p.bins == [1,3]
    @test p.falls ≈ [0.9995^2,0]
    @test p.crossings ≈ [0.9995^2,0.2]
    @test p.prior ≈ p.falls[1]/sum(p.crossings)
    @test p.alpha ≈ p.falls .+ p.prior
    @test p.beta ≈ p.crossings .+ 2 .- p.falls .- p.prior
    @test sample_reset(rng,c).mode == :review
    @test length(c.cache) == 1
    # The practice cache is held for eight simulator steps.
    cached = only(c.cache)
    for _ in 1:7
        observe_step!(c,2,1,0.3)
        @test sample_reset(rng,c).clip == c.clip[cached]
    end
    # The apparent second fall is refuted by clean physics traversals.
    hits = 0
    for _ in 1:100
        for _ in 1:8
            observe_step!(c,2,1,0.3)
        end
        hits += sample_reset(rng,c).clip == 1
    end
    @test hits > 95
    @test screen_clips!(c, [zeros(10),zeros(10)]).learned == 1
end

@testset "Bisection and carried states" begin
    rng = Xoshiro(11)
    c = Curriculum([61]; bin_frames=5, warmup=0, review_share=0, reverse_share=1)
    # A simulator fall puts the eighth bin first in the reverse set.
    @test observe_step!(c,1,35,1.1)
    r = sample_reset(rng,c)
    @test (r.mode,r.target,r.frame,r.lead) == (:reverse,8,16,4)
    @test observe_step!(c,r,r.frame,1.1)
    r = sample_reset(rng,c)
    @test r.lead == 1
    @test !observe_step!(c,r,40,0.1)
    @test r.deadline == 46
    @test observe_step!(c,r,45,0.1)
    @test sample_reset(rng,c).lead == 2

    c = Curriculum([8,8]; bin_frames=3, carry_slots=1)
    state = (q=[0.12], a=[0.5])
    observe_step!(c,1,3,0.5; state)
    state.q[1] = 99
    plans = [sample_reset(rng,c) for _ in 1:100]
    @test all(p -> p.mode == :base && p.frame < 8, plans)
    @test all(p -> p.carried === nothing || (p.clip == 1 && p.frame == 4), plans)
    carried = filter(p -> p.carried !== nothing, plans)
    @test !isempty(carried)
    @test first(carried).carried == (q=[0.12], a=[0.5])
    @test !observe_step!(c,first(carried),6,0.5; state)
    # One slot, the old bin has been evicted. No cross-clip reuse.
    plans = [sample_reset(rng,c) for _ in 1:100]
    @test all(p -> p.carried === nothing || (p.clip == 1 && p.frame == 7), plans)
    @test any(p -> p.carried !== nothing, plans)
    @test observe_step!(c,1,7,0.1)
    @test_throws ArgumentError observe_step!(c,1,8,0.1)
end

@testset "Reference-state balancing" begin
    state(h) = (p=[0.,0.,h], R=[1. 0 0;0 1 0;0 0 1], v=zeros(3), w=zeros(3), q=zeros(29))
    clips = [fill(state(0.65), 151), fill(state(0.85),51)]
    labels = reference_clusters(clips; clusters=2)
    @test labels[1] == labels[2] == labels[3] != labels[4]
    c = Curriculum(length.(clips); clusters=labels)
    rng = Xoshiro(71)
    @test 450 <= count(_ -> sample_reset(rng,c).clip == 2, 1:1000) <= 550
    @test reference_clusters([last(clips)]) == [1]
end

@testset "FailureSegmentReset CPU parity" begin
    # Upstream 5b88138, one environment, two mirror clips of 101 frames.
    # Set root height error to 0.25 * margin, no tilt, track reward 0.1 * track.
    # Its repeated float32 decay differs slightly from our lazy float64 powers.
    c = Curriculum([101,101]; names=["walk","walk_M"], warmup=0)
    screen_clips!(c, [[.7;zeros(99)], [.8;zeros(99)]]; exam=false)
    for i in 0:199
        f = 7i % 100
        observe_step!(c, i%2+1, f+1, (i%13)/11; from_start=i%3==0 || f==1, track=(i%5)/4)
    end
    @test segment_hazards(c) ≈ repeat([6.02166176,9.58723068],2) rtol=5e-6
    @test review_posterior(c).falls ≈ [2.84099078,4.78735971,2.85952234,3.81457925] rtol=5e-6
end
