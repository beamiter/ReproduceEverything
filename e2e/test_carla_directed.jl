module DirectedTests
using Test
include("run_carla_directed.jl")
struct StoppedFixture end
JuliaFunE2E.reset_recovery!(::StoppedFixture;kwargs...)=(;camera=(;speed=0f0,collisions=0,lane_invasions=1),s=0.,total=1.,goal_distance=1.,signed_cte=2.,signed_heading=0.,recovery_time=-1.,terminal=3)
@testset "explicit collection seed schedule preserves default and bounds" begin
    seeds=JuliaFunE2E.contract_episode_seeds
    @test seeds(["a","b"],20)==[21,22]
    @test seeds(["a","b"],20,[3,3])==[3,3]
    @test_throws ErrorException seeds(["a","b"],0,[1])
    @test_throws ErrorException seeds(["a"],0,[-1])
    @test_throws ErrorException seeds(["a"],0,[1.5])
    @test directed_main(["--help"])===nothing
    @test_throws ErrorException directed_main(["--unknown","x"])
    mktempdir() do directory
        meta=collect_control_contract!(StoppedFixture(),directory;case_ids=["blocked"],seedbase=0,driver=:teacher,maxsteps=1)
        @test meta["samples"]==0
        @test meta["results"][1]["steps"]==0
        @test meta["results"][1]["terminal"]==3
    end
end
end
