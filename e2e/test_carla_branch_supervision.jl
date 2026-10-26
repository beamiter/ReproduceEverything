module BranchSupervisionTests
using Test
include("run_carla_branch_fit.jl")
@testset "one loss intervention, same inference" begin
    Random.seed!(1810001);base=VisualDrivingPolicy(navigation=true);a=ReflectionDrivingPolicy(deepcopy(base),true);b=deepcopy(a)
    x=rand(Float32,64,40,3,2);v=Float32[2.8,3.];c=Float32[1 0;0 0;0 1];y=Float32[-.2 .2;.1 .3]
    before=fit_parameter_hash(a)
    @test all(p->p isa Array,Flux.trainables(a))
    @test fit_parameter_hash(a)==fit_parameter_hash(b)
    @test visual_actions(a,x,v,c)==visual_actions(b,x,v,c)
    z1,z2=supervised_branches(a,x,v,c)
    meanloss=weighted_action_mse((z1.+z2)./2f0,y)
    separate=.5f0*(weighted_action_mse(z1,y)+weighted_action_mse(z2,y))
    @test supervision_loss(a,x,v,y,c,:mean_only)==reflection_loss(a,x,v,y,c)
    @test supervision_loss(a,x,v,y,c,:separate)≈separate
    @test separate≈meanloss+.25f0*weighted_action_mse(z1,z2) atol=1e-7
    @test separate>=meanloss-1e-7
    @test_throws ErrorException supervision_loss(a,x,v,y,c,:unknown)
    @test_throws ErrorException supervised_branches(ReflectionDrivingPolicy(base,false),x,v,c)
    for kind in (:mean_only,:separate)
        loss,g=Flux.withgradient(m->supervision_loss(m,x,v,y,c,kind),a)
        @test isfinite(loss)&&all(isfinite,fit_parameter_vector(g[1]))
        @test norm(g[1].base.encoder.layers[1].weight)>0
    end
    @test fit_parameter_hash(a)==before # gradients only; no fixture optimizer update
    # Independent central differences before any real-data training.
    m=Flux.f64(b);xx=Float64.(x[:,:,:,1:1]);vv=Float64[3];cc=Float64.(c[:,1:1]);yy=Float64.(y[:,1:1])
    _,g=Flux.withgradient(n->supervision_loss(n,xx,vv,yy,cc,:separate),m)
    for (p,ad) in ((m.base.encoder[1].weight,g[1].base.encoder.layers[1].weight),(m.base.head[2].weight,g[1].base.head.layers[2].weight))
        i=argmax(abs.(ad));old=p[i];eps=1e-6;p[i]=old+eps;plus=supervision_loss(m,xx,vv,yy,cc,:separate)
        p[i]=old-eps;minus=supervision_loss(m,xx,vv,yy,cc,:separate);p[i]=old
        @test isapprox((plus-minus)/(2eps),ad[i];rtol=.005,atol=1e-7)
    end
end
end
