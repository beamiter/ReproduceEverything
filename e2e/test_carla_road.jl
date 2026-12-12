module CarlaRoadTests
using Test,Flux,Random
include("load_runtime.jl")
using .JuliaFunE2E
@testset "photometric training preserves source pixels and gradients" begin
    Random.seed!(31)
    images=rand(Float32,64,40,3,4);original=copy(images)
    data=(;images,speeds=fill(2f0,4),labels=Float32[-.2 .2 0 .1;.2 .2 .2 .2],commands=repeat(Float32[0,1,0],1,4),split=:train)
    model=VisualDrivingPolicy(;navigation=true)
    result=fit_visual_policy!(model,data;epochs=1,batchsize=4,photometric_augmentation=true)
    @test data.images==original
    @test result.first_cnn_gradient_norm>0
    @test result.cnn_weight_change>0
    @test all(isfinite,result.losses)
end
end
module CarlaRoadCLITests
using Test
include("run_carla_road.jl")
@testset "road CLI help is side effect free" begin
    @test road_main(["--help"])===nothing
end
end
