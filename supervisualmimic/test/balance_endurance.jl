module EnduranceCLI
include("../scripts/balance_endurance.jl")
end

@testset "Long walks and third-segment restarts" begin
    b = EnduranceCLI
    @test_throws ArgumentError b.endurance_plan(:invalid,1,1)
    @test_throws ArgumentError b.endurance_plan(:triple,7,1)
    @test_throws ArgumentError b.balance_endurance("","",0)
    long = b.endurance_plan(:long40,1,1)
    @test long.walks == (2000,) && long.stand == 50 && long.stop == 100
    @test b.stress_pass(2000,4.,32,0.,0.)
    @test !b.stress_pass(2000,4.,31,0.,0.)
    @test !b.stress_pass(2000,3.99,32,0.,0.)
    cases = [(i,s) for i in 1:6 for s in 1:3]
    plans = [b.endurance_plan(:triple,i,s) for (i,s) in cases]
    @test allunique(p.walks for p in plans)
    @test all(p->length(p.walks)==3 && last(p.walks) in 125:500,plans)
    @test all(p.walks[1:2]==b.timing_plan(i,s).walks for (p,(i,s)) in zip(plans,cases))
    @test reverse(plans) == [b.endurance_plan(:triple,i,s) for (i,s) in reverse(cases)]
    @test isnothing(b.endurance_stats([]))
    function row(fall_segment,lateral)
        fall = isnothing(fall_segment) ? nothing : 10
        (;walks=(150,200,250),fall_segment,fall,max_lateral=lateral,
          passed=isnothing(fall) && lateral<=0.5,forward=1.,end_speed=0.,
          left=8,right=8,max_drift=1.)
    end
    rows = [row(nothing,0.5),row(nothing,0.6),row(0,0.1),row(2,0.2),row(3,0.6)]
    stats = b.endurance_stats(rows)
    @test stats.passed == 1 && stats.falls == 3 && stats.falls_standing == 1
    @test stats.falls_by_segment == [0,1,1]
    @test stats.lateral_exceeded_upright == 1
    @test stats.mean_max_lateral ≈ 0.4
    trials = [(;row(nothing,seed==1 ? 0. : 0.6)...,mode,seed)
              for seed in 1:3 for i in 1:6 for mode in b.ENDURANCE_MODES]
    summary = b.endurance_summary(trials)
    @test summary.nominal_repeats_per_mode == 6
    @test summary.nominal.triple.passed == 6
    @test summary.perturbed.triple.episodes == 12
    @test summary.perturbed.long40.lateral_exceeded_upright == 12
    @test summary.stats.long40.episodes == 18
    @test isnothing(b.endurance_summary(trials[1:12]).perturbed.triple)
end
