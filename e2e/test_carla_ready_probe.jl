module ReadyProbeTests
using Test
include("run_carla_ready_probe.jl")
@testset "readiness handshake is frame aligned and fail closed" begin
    @test parse_preparation_status("PREPSTATUS 1 25 100",100)==(;ready=true,ticks=25)
    @test parse_preparation_status("PREPSTATUS 0 28 100",100)==(;ready=false,ticks=28)
    @test_throws ErrorException parse_preparation_status("PREPSTATUS 1 25 99",100)
    @test_throws ErrorException parse_preparation_status("PREPSTATUS 2 25 100",100)
    @test_throws ErrorException parse_preparation_status("PREPSTATUS 1 33 100",100)
    @test_throws ErrorException parse_preparation_status("PREPSTATUS 1 25 100 extra",100)
    @test_throws ErrorException preparation_status((;mode=:infer,closed=false))
end
end
