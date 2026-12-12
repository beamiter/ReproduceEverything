module CarlaTransferTests
using Test,Flux,Random
include("load_runtime.jl")
using .JuliaFunE2E
@testset "color control preserves batch and exposure pairing" begin
    rng=MersenneTwister(71)
    images=rand(rng,Float32,64,40,3,6);original=copy(images)
    data=(;images,speeds=fill(2f0,6),labels=Float32[-.2 .2 0 .1 -.1 .3;.2 .2 .2 .2 .2 .2],commands=repeat(Float32[0,1,0],1,6),split=:train)
    model=VisualDrivingPolicy(;navigation=true);traces=[Any[],Any[]]
    results=map(1:2) do arm
        audit=(epoch,ids,x)->push!(traces[arm],(epoch,copy(ids),copy(x)))
        fit_visual_policy!(deepcopy(model),data;epochs=2,batchsize=3,seed=41501,photometric_augmentation=true,color_augmentation=arm==2,batch_audit=audit)
    end
    @test traces[1]==traces[2]
    @test images==original
    @test all(r->r.first_cnn_gradient_norm>0 && r.cnn_weight_change>0 && all(isfinite,r.losses),results)
    @test results[1].losses!=results[2].losses
    @test fieldnames(RouteObservation)==(:image,:speed,:command)
end
end
module CarlaTransferCLITests
using Test
include("run_carla_transfer_diagnostics.jl")
@testset "diagnostic CLI help does not connect" begin
    @test transfer_diagnostics(["--help"])===nothing
end
end
