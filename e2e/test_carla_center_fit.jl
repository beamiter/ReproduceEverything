module CenterFitTests
using Test
include("run_carla_center_fit.jl")
@testset "explicit one or multiple TRAIN sources" begin
    @test center_data_paths("teacher")==["teacher"]
    @test center_data_paths(["teacher","learner"])==["teacher","learner"]
    @test_throws ErrorException center_data_paths([])
    @test_throws ErrorException center_data_paths(["teacher",1])
    @test_throws ErrorException center_data_paths([""])
end
@testset "paired real CNN updates use independent Adam states and shared slots" begin
    Random.seed!(1006001);initial=VisualDrivingPolicy(navigation=true);before=fit_parameter_hash(initial);models=[deepcopy(initial),deepcopy(initial)];opts=[Flux.setup(Flux.Adam(.0003f0),m) for m in models]
    data=(;images=rand(Float32,64,40,3,4),speeds=fill(3f0,4),commands=repeat(Float32[0,1,0],1,4),labels=Float32[-.2 .2 -.1 .1;.2 .2 .2 .2])
    for ids in ([1,2],[3,4])
        untouched=fit_parameter_hash(models[2]);a=center_update!(models[1],opts[1],data,ids)
        @test fit_parameter_hash(models[2])==untouched
        b=center_update!(models[2],opts[2],data,ids)
        @test fit_parameter_hash(models[1])==fit_parameter_hash(models[2])
        @test a==b && a.cnn_gradient>0
    end
    @test fit_parameter_hash(initial)==before
    @test fit_parameter_hash(models[1])!=before
end
end
