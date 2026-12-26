module StopsCLI
include("../scripts/balance_stops.jl")
include("../scripts/compare_stops.jl")
end

@testset "Last stop and extended standing" begin
    b = StopsCLI
    @test_throws ArgumentError b.balance_stops("","",1:31)
    @test_throws ArgumentError b.balance_stops("","",31:22)
    @test_throws ArgumentError b.balance_stops("","",22:2:30)
    plan = b.STRESS_PLANS.restart
    @test b.EXTRA_STAND == 150
    @test b.stop_fall(plan,nothing) == (fall_phase=nothing,fall_step=nothing)
    @test_throws ArgumentError b.stop_fall(plan,0)
    @test_throws ArgumentError b.stop_fall(plan,901)
    for (phase,a,z) in ((:stand,1,50),(:walk1,51,300),(:stop1,301,400),
                        (:walk2,401,650),(:stop2,651,750),(:extension,751,900))
        @test b.stop_fall(plan,a) == (fall_phase=phase,fall_step=1)
        @test b.stop_fall(plan,z) == (fall_phase=phase,fall_step=z-a+1)
    end

    row = (passed=true,fall=nothing,end_speed=0.11)
    extra = (fall=nothing,stop_drift=0.25,max_lateral=0.50,end_speed=0.20)
    success = b.stop_result(plan,row,extra)
    @test success.passed && success.extended_passed
    @test success.end_speed == 0.11 && success.extension.end_speed == 0.20
    for change in ((stop_drift=0.251,),(max_lateral=0.501,),(end_speed=0.201,))
        failed = b.stop_result(plan,row,(;extra...,change...))
        @test failed.passed && !failed.extended_passed
    end
    @test !b.stop_result(plan,(;row...,passed=false),extra).extended_passed
    early = b.stop_result(plan,(passed=false,fall=750),nothing)
    late = b.stop_result(plan,row,(;extra...,fall=751))
    @test !early.extended_passed && early.fall_phase==:stop2 && early.fall_step==100
    @test late.passed && !late.extended_passed && isnothing(late.fall)
    @test late.fall_phase==:extension && late.fall_step==1
    stats = b.stop_stats([success,early,late])
    @test stats.episodes==3 && stats.passed==2 && stats.extended_passed==1
    @test stats.falls_by_phase == (stand=0,walk1=0,stop1=0,walk2=0,stop2=1,extension=1)
end

@testset "Paired final-stop audit" begin
    b = StopsCLI
    dir = joinpath(@__DIR__,"..","results","balance","stops")
    report = JSON3.read(read(joinpath(dir,"previous-held.json")))
    same = b.compare_stops(report,(;report...,rows=reverse(report.rows)))
    @test same.episodes == 60
    @test same.original.old == same.original.new == 56
    @test same.extended.both == 54 && same.common.episodes == 54
    @test same.falls.old.extension == 2
    @test same.common.old == same.common.new
    @test same.extended.improved == same.extended.regressed == 0
    @test_throws ArgumentError b.compare_stops(report,(;report...,rows=report.rows[2:end]))
    @test_throws ArgumentError b.stop_index((;report...,rows=[report.rows;report.rows[1:1]]))
    @test_throws ArgumentError b.compare_stops(report,(;report...,schedule=(;extra_stand=0)))
    function edited(changes)
        row = (;first(report.rows)...,changes...)
        (;report...,rows=Any[row;report.rows[2:end]])
    end
    @test_throws ArgumentError b.compare_stops(report,edited((;walks=[1,1])))
    @test_throws ArgumentError b.stop_index(edited((;passed=false,extended_passed=true)))
    @test_throws ArgumentError b.stop_index(edited((;fall=nothing,extension=nothing)))
end
