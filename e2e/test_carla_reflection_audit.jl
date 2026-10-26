module ReflectionAuditTests
using Test
include("run_carla_reflection_audit.jl")
@testset "independent non-square RGB/axis reference" begin
    w,h=5,3;bytes=UInt8[10y+3x+c for y in 0:h-1 for x in 0:w-1 for c in 1:3]
    x=reference_rgb(bytes;w,h)
    @test size(x)==(w,h,3)
    @test x[1,1,1]==1f0/255f0
    @test x[5,3,3]==35f0/255f0
    z=reshape(x,w,h,3,1);m=reference_horizontal(z)
    @test m[1,1,1,1]==z[5,1,1,1]
    @test m[5,3,3,1]==z[1,3,3,1]
    @test m==reverse(z;dims=1)
    @test m!=reverse(z;dims=2)
    @test m!=reverse(z;dims=3)
    @test reference_horizontal(m)==z
    @test_throws ErrorException reference_rgb(bytes[1:end-1];w,h)
end
@testset "independent action/nav projection and pre-tanh context" begin
    a=Float32[-.2 .3;.4 -.2];b=Float32[.6 -.1;.2 .5]
    p=reference_projection(a,b)
    @test p≈Float32[-.4 .2;.3 .15]
    @test reference_projection(b,a)[1,:]==-p[1,:]
    @test reference_projection(b,a)[2,:]==p[2,:]
    @test p!=.5f0.*(a.+b) # catches missing steering sign reversal
    c=Matrix{Float32}(I,3,3)
    @test mirror_navigation(c)==c[:,[3,2,1]]
    @test mirror_navigation(mirror_navigation(c))==c
    Random.seed!(1800001);base=VisualDrivingPolicy(navigation=true);hash=fit_parameter_hash(base)
    x=rand(Float32,64,40,3,3);v=Float32[0,3,8]
    y,raw=manual_context_action(base,x,v,c)
    @test y==tanh.(raw)
    @test y==visual_actions(base,x,v,c)
    model=ReflectionDrivingPolicy(base,true)
    @test visual_actions(model,x,v,c)≈reference_projection(y,visual_actions(base,reference_horizontal(x),v,c[[3,2,1],:])) atol=2e-6
    @test fit_parameter_hash(base)==hash # no gradient or update in this audit suite
end
end
