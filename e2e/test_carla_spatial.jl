module SpatialPolicyTests
using Test,Flux,Random,Serialization
include("load_runtime.jl");using .JuliaFunE2E
@testset "fixed spatial prior, equal capacity and actual image gradient" begin
    Random.seed!(51);raw=VisualDrivingPolicy(;navigation=true);gated=spatial_gate_policy(raw)
    @test sum(length,Flux.trainables(raw))==sum(length,Flux.trainables(gated))==36626
    @test all(a==b for (a,b) in zip(Flux.trainables(raw),Flux.trainables(gated)))
    features=rand(Float32,32,20,8,2);masked=gated.encoder[2](features)
    @test all(iszero,masked[:,1:6,:,:])
    @test masked[:,7:end,:,:]==features[:,7:end,:,:]
    @test_throws DimensionMismatch gated.encoder[2](rand(Float32,16,10,8,2))
    @test_throws ErrorException spatial_gate_policy(gated)
    before=copy(gated.encoder[2].mask)
    data=(images=rand(Float32,64,40,3,4),speeds=fill(2f0,4),labels=Float32[-.2 .2 -.1 .1;.2 .2 .2 .2],commands=repeat(Float32[0,1,0],1,4),split=:train)
    result=fit_visual_policy!(gated,data;epochs=1,batchsize=4)
    @test result.first_cnn_gradient_norm>0 && result.cnn_weight_change>0
    @test gated.encoder[2].mask==before
    io=IOBuffer();serialize(io,gated);seekstart(io);restored=deserialize(io)
    obs=route_observation(data.images[:,:,:,1],2.,2)
    @test route_policy_control(restored,obs)==route_policy_control(gated,obs)
    @test fieldnames(RouteObservation)==(:image,:speed,:command)
end
end
module SpatialCLITests
using Test
include("run_carla_spatial.jl")
@testset "spatial CLI validates before simulator access" begin
    @test spatial_main(["--help"])===nothing
    @test_throws ErrorException spatial_main(["--unknown","x"])
    @test_throws ErrorException spatial_main(["--action","invalid"])
end
end
