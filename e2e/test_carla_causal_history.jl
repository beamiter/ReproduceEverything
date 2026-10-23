module CausalHistoryTests
using Test
include("check_carla_causal_history.jl")
@testset "causal reset, padding, frame/timestamp contract" begin
    b=CausalRGBBuffer();x=fill(.1f0,64,40,3);y=fill(.2f0,64,40,3);z=fill(.3f0,64,40,3)
    @test_throws ErrorException push_history!(b,x,1,0.;episode="a")
    begin_episode!(b,"a");@test push_history!(b,x,100,1.;episode="a")==cat(x,x,x;dims=3)
    x.=.9f0 # buffer owns copies
    @test b.images[1][1]==.1f0
    q=push_history!(b,y,101,1.05;episode="a");@test q[:,:,1:3]==q[:,:,4:6]&&q[1,1,7]==.2f0
    q=push_history!(b,z,102,1.1;episode="a");@test q[1,1,:]==repeat(Float32[.1,.2,.3];inner=3)
    @test_throws ErrorException push_history!(b,z,102,1.15;episode="a")
    @test_throws ErrorException push_history!(b,z,104,1.15;episode="a")
    @test_throws ErrorException push_history!(b,z,103,1.3;episode="a")
    @test_throws ErrorException push_history!(b,z,103,1.15;episode="b")
    @test length(b.frames)==3
    begin_episode!(b,"b");@test push_history!(b,z,1,0.;episode="b")==cat(z,z,z;dims=3)
    @test_throws ErrorException push_history!(b,fill(NaN32,64,40,3),2,.05;episode="b")
end
@testset "matched parameter count and true CNN/history gradient" begin
    Random.seed!(1510000);base=VisualDrivingPolicy(navigation=true);before=fit_parameter_hash(base);a=causal_policy(base);b=deepcopy(a)
    @test fit_parameter_hash(a)==fit_parameter_hash(b)
    @test sum(length,Flux.trainables(a))==37826
    x=rand(Float32,64,40,3,2);h=cat(x,x,x;dims=3);v=Float32[2.8,3.];c=Float32[0 0;1 1;0 0];y=Float32[-.2 .2;.1 .1]
    @test maximum(abs.(history_actions(a,h,v,c).-visual_actions(base,x,v,c)))<2e-6
    @test repeat_current(h)==h
    h[:,:,1:3,:].*=.5f0
    loss,g=Flux.withgradient(m->history_loss(m,h,v,y,c),a)
    @test isfinite(loss)&&all(isfinite,fit_parameter_vector(g[1]))
    @test all(norm(g[1].encoder.layers[1].weight[:,:,ix,:])>0 for ix in (1:3,4:6,7:9))
    Flux.update!(Flux.setup(Flux.Adam(.0003f0),a),a,g[1]);@test fit_parameter_hash(a)!=fit_parameter_hash(b)
    @test fit_parameter_hash(base)==before
end
end
