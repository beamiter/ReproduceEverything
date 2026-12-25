module TimingCLI
include("../scripts/balance_timing.jl")
end

@testset "Paired non-periodic walk durations" begin
    b = TimingCLI
    plans = [b.timing_plan(i,seed) for seed in 1:3 for i in 1:6]
    @test length(plans) == 18
    @test all(p->p.stand == 50 && p.stop == 100 && p.side_speed == 0,plans)
    @test all(p->length(p.walks) == 2 && all(t->125 <= t <= 500,p.walks),plans)
    @test allunique(p.walks for p in plans)
    @test reverse(plans) == [b.timing_plan(i,seed) for seed in 3:-1:1 for i in 6:-1:1]
    @test b.stress_pass(125,0.25,2,0.,0.)
    @test !b.stress_pass(126,0.5,2,0.,0.)
    @test !b.stress_pass(500,0.9,8,0.,0.)
    @test_throws ArgumentError b.timing_plan(0,1)
    @test_throws ArgumentError b.timing_plan(1,0)
    @test_throws ArgumentError b.balance_timing("","",0)
end
