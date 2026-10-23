module StateProbeTests
using Test
include("run_carla_state_probe.jl")
@testset "shadow boundary hashes real input and cannot submit control" begin
    @test state_probe_main(["--help"])===nothing
    @test_throws ErrorException state_probe_main(String[])
    @test_throws ErrorException state_probe_main(["--unknown","x"])
    Random.seed!(62201);model=VisualDrivingPolicy(navigation=true);before=fit_parameter_hash(model);image=rand(Float32,64,40,3);original=copy(image)
    shadow=probe_shadow(model,image,3f0,2)
    data=(;images=reshape(image,64,40,3,1),speeds=Float32[3],commands=reshape(Float32[0,1,0],3,1))
    @test shadow.input_sha256==scale_input_hash(data,1)
    control=route_policy_control(model,route_observation(image,3,2))
    @test control[1]==clamp(shadow.steer,-.7f0,.7f0)
    @test isfinite(shadow.drive)
    @test image==original
    @test fit_parameter_hash(model)==before
end
end
