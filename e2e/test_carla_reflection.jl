module ReflectionTests
using Test
include("run_carla_reflection_fit.jl")
@testset "reflection constraint and matched control" begin
    Random.seed!(1730001);raw=VisualDrivingPolicy(navigation=true);before=fit_parameter_hash(raw)
    a=ReflectionDrivingPolicy(deepcopy(raw),false);b=ReflectionDrivingPolicy(deepcopy(raw),true)
    x=rand(Float32,64,40,3,3);v=Float32[2.8,3.,3.1];c=Float32[1 0 0;0 1 0;0 0 1];y=Float32[-.2 0 .2;.2 .1 .2]
    @test sum(length,Flux.trainables(a))==sum(length,Flux.trainables(b))==36626
    @test fit_parameter_hash(a)==fit_parameter_hash(b)==before
    @test visual_actions(a,x,v,c)==visual_actions(raw,x,v,c)
    z=visual_actions(b,x,v,c);q=visual_actions(b,reverse(x;dims=1),v,mirror_navigation(c))
    @test z[1,:]==-q[1,:]
    @test z[2,:]==q[2,:]
    @test mirror_navigation(mirror_navigation(c))==c
    @test x==reverse(reverse(x;dims=1);dims=1)
    @test_throws DimensionMismatch visual_actions(b,x,v[1:2],c)
    @test_throws DimensionMismatch visual_actions(b,x,v,c[:,1:2])
    @test_throws DimensionMismatch mirror_navigation(ones(2,3))
    @test mirror_navigation(nothing)===nothing
    for m in (a,b)
        loss,g=Flux.withgradient(n->reflection_loss(n,x,v,y,c),m)
        @test isfinite(loss)&&all(isfinite,fit_parameter_vector(g[1]))
        @test norm(g[1].base.encoder.layers[1].weight)>0
        Flux.update!(Flux.setup(Flux.Adam(.0003f0),m),m,g[1])
        @test fit_parameter_hash(m)!=before
    end
    @test fit_parameter_hash(raw)==before
    mktemp() do file,io
        serialize(io,b);close(io);r=deserialize(file)
        @test visual_actions(r,x,v,c)==visual_actions(b,x,v,c)
    end
    # A genuinely measured finite difference on a tiny deterministic Float64 batch.
    m=Flux.f64(ReflectionDrivingPolicy(deepcopy(raw),true));xx=Float64.(x[:,:,:,1:1]);vv=Float64[3];cc=Float64.(c[:,1:1]);yy=Float64.(y[:,1:1])
    _,g=Flux.withgradient(n->reflection_loss(n,xx,vv,yy,cc),m)
    for (p,ad) in [(m.base.encoder[1].weight,g[1].base.encoder.layers[1].weight),(m.base.head[2].weight,g[1].base.head.layers[2].weight)]
        i=argmax(abs.(ad));old=p[i];eps=1e-6
        p[i]=old+eps;plus=reflection_loss(m,xx,vv,yy,cc)
        p[i]=old-eps;minus=reflection_loss(m,xx,vv,yy,cc);p[i]=old
        fd=(plus-minus)/(2eps)
        @test isapprox(fd,ad[i];atol=1e-7,rtol=.005)
    end
end
end
