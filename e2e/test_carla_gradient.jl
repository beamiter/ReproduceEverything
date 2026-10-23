module GradientTests
using Test
include("run_carla_gradient.jl")
@testset "exposure reduction and diagnostic TRAIN boundary" begin
    @test gradient_main(["--help"])===nothing
    @test_throws ErrorException gradient_main(String[])
    @test_throws ErrorException gradient_main(["--unknown","x"])
    rng=MersenneTwister(61041);Random.seed!(61041);model=VisualDrivingPolicy(navigation=true)
    data=(;images=rand(rng,Float32,64,40,3,4),speeds=fill(2f0,4),labels=Float32[-.1 -.2 .1 .2;.2 .3 .4 .5],commands=repeat(reshape(Float32[0,1,0],3,1),1,4))
    uniform=JuliaFunE2E._visual_loss(model,data.images,data.speeds,data.labels,data.commands)
    @test exposure_loss(model,data,1:4,fill(.25f0,4))≈uniform rtol=1e-6
    @test exposure_loss(model,data,1:4,Float32[.1,.2,.3,.4])≈.3*exposure_loss(model,data,1:2,Float32[1/3,2/3])+.7*exposure_loss(model,data,3:4,Float32[3/7,4/7]) rtol=1e-6
    relation=vector_relation([1.,0],[-1.,0]);@test relation["cosine"]==-1
    @test !vector_relation(zeros(2),ones(2))["cosine_defined"]
    rows=[Dict("side"=>i<=2 ? "right" : "left","driver"=>"learner","role"=>"train") for i in 1:4];batch=repeat([1,2,3,4],16)
    branches=counterfactual_ids(batch,rows,data.labels)
    @test length(branches["right_negative_only"])==32
    @test length(unique(branches["right_negative_only"]))==2
    bad=deepcopy(rows);bad[1]["role"]="development"
    @test_throws ErrorException counterfactual_ids(batch,bad,data.labels)
    @test_throws ErrorException counterfactual_ids(fill(3,64),rows,data.labels)
    original=fit_parameter_hash(model);local_model=deepcopy(model);state=Flux.setup(Flux.Adam(.0003f0),local_model)
    _,g=Flux.withgradient(m->exposure_loss(m,data,1:4,fill(.25f0,4)),local_model);Flux.update!(state,local_model,g[1])
    @test fit_parameter_hash(model)==original
    @test fit_parameter_hash(local_model)!=original
end
end
