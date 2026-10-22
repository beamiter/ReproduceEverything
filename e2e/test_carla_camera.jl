module CameraAuditCLITests
using Test
include("run_carla_camera.jl")
@testset "camera diagnostic CLI validates before connecting" begin
    @test camera_main(["--help"])===nothing
    @test_throws ErrorException camera_main(["--unknown","x"])
    @test_throws ErrorException camera_main(String[])
    @test fieldnames(RouteObservation)==(:image,:speed,:command)
end
end

module CameraReplayCLITests
using Test
include("replay_carla_camera.jl")
@testset "camera offline replay fails before reading data" begin
    @test replay_camera_main(["--help"])===nothing
    @test_throws ErrorException replay_camera_main(["--unknown","x"])
    @test_throws ErrorException replay_camera_main(String[])
end
end
