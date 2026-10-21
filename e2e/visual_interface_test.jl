module VisualInterfaceTests
using Test,Flux,Random,Statistics
include("e2e_final.jl")
using .JuliaFunE2E
# Opt-in source of actual rendered test pixels; absent from the core policy.
Base.include(JuliaFunE2E,joinpath(@__DIR__,"carla","testsupport","road_fixture.jl"))

@testset "Simulator-independent visual policy boundary" begin
    Random.seed!(14821)
    scene=first(visual_scenarios(split=:validation,seed=50001,count=1))
    image=render_road(scene,scene.state0)
    obs=visual_observation(image,scene.state0[4])
    @test size(obs.image)==(64,40,3)
    @test all(x->0<=x<=1,image)
    @test !hasproperty(obs,:state) && !hasproperty(obs,:scenario) && !hasproperty(obs,:teacher)
    @test_throws ArgumentError visual_observation(fill(NaN32,64,40,3),4)
    @test_throws ArgumentError visual_observation(image,Inf32)
    @test_throws DimensionMismatch visual_observation(zeros(64,40),4)
    model=VisualDrivingPolicy()
    x=reshape(image,64,40,3,1)
    v=Float32[obs.speed]
    labels=reshape(JuliaFunE2E.visual_teacher(scene,scene.state0)./Float32[0.45,3],2,1)
    loss,g=Flux.withgradient(m->mean(abs2,visual_actions(m,x,v).-labels),model)
    cnn_gradient=g[1].encoder.layers[1].weight
    @test isfinite(loss) && all(isfinite,cnn_gradient)
    @test sum(abs2,cnn_gradient)>0
    pixel_gradient=only(Flux.gradient(z->sum(abs2,visual_actions(model,z,v)),x))
    @test all(isfinite,pixel_gradient) && sum(abs2,pixel_gradient)>0
    before=copy(model.encoder[1].weight)
    opt=Flux.setup(Flux.Adam(0.001f0),model)
    Flux.update!(opt,model,g[1])
    @test model.encoder[1].weight!=before
    @test all(isfinite,model(obs))
    @test model(obs)!=model(visual_observation(zeros(Float32,64,40,3),obs.speed))
    a=visual_step(scene,scene.state0,Float32[0.2,0],Float32[0,0])
    b=visual_step(scene,scene.state0,Float32[-0.2,0],Float32[0,0])
    @test a.state!=b.state
    @test render_road(scene,a.state)!=render_road(scene,b.state)
    @test_throws ArgumentError fit_visual_policy!(model,(;split=:train,images=zeros(Float32,64,40,3,0),speeds=Float32[],labels=zeros(Float32,2,0)))
    @test_throws ArgumentError fit_visual_policy!(model,(;split=:test,images=x,speeds=v,labels))
    trained=fit_visual_policy!(model,(;split=:train,images=x,speeds=v,labels);epochs=1)
    @test isfinite(trained.first_cnn_gradient_norm) && trained.first_cnn_gradient_norm>0
    @test isfinite(trained.cnn_weight_change) && trained.cnn_weight_change>0
end
end
