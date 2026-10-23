module CarlaFailClosedTests
using Test
include("run_carla_ready_policy.jl")
function peer(stale=false)
    fixture=joinpath(@__DIR__,"carla","protocol_fixture.py")
    io=open(stale ? `python3 $fixture --stale-once` : `python3 $fixture`,"r+")
    @test readline(io)=="READY JFCARLA1 0.9.16"
    session=CarlaSession(io,2.,-1,-Inf,:infer,false)
    reset_carla!(session;seed=1,spawn_index=0);session
end
@testset "missing input and stale peer request brake and prohibit further actions" begin
    s=peer()
    try
        @test_throws Exception ready_policy_observation(s,nothing,3f0,2)
        @test s.mode===:fault
        @test_throws ArgumentError step_carla!(s,(0.,.2,0.))
        reset_carla!(s;seed=2,spawn_index=0)
        @test step_carla!(s,(0.,.2,0.)).id==101
        @test_throws ArgumentError step_carla!(s,nothing)
        @test s.mode===:fault
    finally close_carla!(s) end
    s=peer(true)
    try
        @test_throws TaskFailedException step_carla!(s,(0.,.2,0.))
        @test s.mode===:fault
        @test_throws ArgumentError step_carla!(s,(0.,.2,0.))
        reset_carla!(s;seed=3,spawn_index=0)
        @test step_carla!(s,(0.,.2,0.)).id==101
    finally close_carla!(s) end
end
@testset "invalid recovery metadata latches stop before another control" begin
    fixture=joinpath(@__DIR__,"carla","protocol_fixture.py")
    io=open(`python3 $fixture --bad-recovery-metadata`,"r+")
    @test readline(io)=="READY JFCARLA1 0.9.16"
    s=CarlaSession(io,2.,-1,-Inf,:infer,false)
    try
        camera=reset_carla!(s;seed=1,spawn_index=0)
        @test_throws TaskFailedException JuliaFunE2E._recovery_response(s,camera)
        @test s.mode===:fault
        @test_throws ArgumentError step_carla!(s,(0.,.2,0.))
    finally close_carla!(s) end
end
end
