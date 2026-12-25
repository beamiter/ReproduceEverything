module TimingCLI
include("../scripts/balance_timing.jl")
include("../scripts/compare_timing.jl")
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

@testset "Post-brake hold and paired timing audit" begin
    b = TimingCLI
    data = joinpath(@__DIR__,"..","results","balance")
    readreport(file) = JSON3.read(read(joinpath(data,file)))
    @test_throws ArgumentError b.balance_timing("","",1;dwell=-1)
    @test_throws ArgumentError b.balance_timing(joinpath(data,"gait.json"),"",1;dwell=65)

    # A fall on the last control step of a walk belongs to that walk.
    schedule = (stand=50,stop=100)
    cases = (50=>:stand,51=>:walk1,300=>:walk1,301=>:stop1,400=>:stop1,
             401=>:walk2,650=>:walk2,651=>:stop2)
    for (fall,phase) in cases
        @test b.timing_outcome((;fall,walks=(250,250)),schedule,0.5) == phase
    end

    a = readreport("restart-timing.json")
    h = readreport("settled-timing.json")
    historical = readreport("timing.json")
    @test historical.policy_sha256 == a.policy_sha256
    @test historical.rows == a.rows[1:length(historical.rows)]
    @test a.tracking.period == 25 && a.tracking.braking == 35
    @test h.dwell == h.schedule.stop - h.tracking.braking == 65
    x = b.compare_timing(a,h;seeds=2:11)
    y = b.compare_timing(a,h;seeds=12:21)
    @test x.episodes == y.episodes == 60
    @test all(q->sum(values(q.paired))==q.episodes && sum(p.episodes for p in q.phases)==q.episodes,(x,y))
    @test x.paired == (both=30,baseline_only=5,settled_only=6,neither=19)
    @test y.paired == (both=29,baseline_only=11,settled_only=4,neither=16)
    @test x.baseline.passed == 35
    @test x.baseline.stop1 == 2 && x.baseline.walk2 == 19 && x.baseline.stop2 == 1
    @test x.phases[end].episodes == 10 && x.phases[end].baseline == 2
    @test x.latency.restarts == 58 && x.latency.max_steps <= 24
    @test b.compare_timing(a,(;h...,rows=reverse(h.rows));seeds=2:11) == x
    @test_throws ArgumentError b.compare_timing(h,a)
    @test_throws ArgumentError b.compare_timing(a,(;h...,policy_sha256="other"))
    @test_throws ArgumentError b.compare_timing(a,(;h...,rows=h.rows[2:end]))
    @test_throws ArgumentError b.compare_timing(a,(;h...,rows=[h.rows;h.rows[1:1]]))
    wrong = (;first(h.rows)...,walks=(0,0))
    @test_throws ArgumentError b.compare_timing(a,(;h...,rows=Any[wrong;h.rows[2:end]]))
    @test_throws ArgumentError b.compare_timing(a,h;seeds=0:10)
    # The hold starts after braking. First-leg records must agree exactly.
    index = b.timing_index(a)
    names = sort!(unique(r.name for r in a.rows))
    @test all(a.rows) do row
        plan = b.timing_plan(findfirst(==(row.name),names),row.seed)
        Tuple(row.walks) == plan.walks
    end
    @test all(r->r.segments[1] == index[(r.name,r.seed)].segments[1],h.rows)
    @test all(h.rows) do r
        expected = mod(-r.walks[1],h.tracking.period)
        length(r.segments) == 2 ? r.delayed == expected : r.delayed == 0
    end
end
