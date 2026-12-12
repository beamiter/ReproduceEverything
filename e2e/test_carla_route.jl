module CarlaRouteTests
using Test,Random,Flux
include("load_runtime.jl")
using .JuliaFunE2E
@testset "route policy boundary and interventions" begin
    @test fieldnames(RouteObservation)==(:image,:speed,:command)
    image=reshape(Float32.(1:64*40*3)./(64*40*3),64,40,3)
    obs=route_observation(image,2.,1)
    @test_throws ArgumentError route_observation(image,2.,0)
    @test_throws ArgumentError route_observation(fill(NaN32,64,40,3),2.,1)
    rng=MersenneTwister(2)
    shuffled=intervene_image(image,:shuffle,image,rng)
    @test shuffled!=image
    @test sort(collect(eachrow(reshape(shuffled,:,3))))==sort(collect(eachrow(reshape(image,:,3))))
    @test intervene_image(image,:normal,image,rng)===image
    @test all(iszero,intervene_image(image,:black,image,rng))
    @test intervene_image(shuffled,:frozen,image,rng)===image
    model=VisualDrivingPolicy(;navigation=true)
    x=reshape(shuffled,64,40,3,1);v=Float32[2];c=reshape(Float32[1,0,0],3,1)
    raw=JuliaFunE2E.visual_actions(model,x,v,c)
    actual=route_policy_control(model,route_observation(shuffled,2.,1))
    @test actual==(clamp(raw[1],-.7f0,.7f0),clamp(raw[2],0f0,.6f0),clamp(-raw[2],0f0,1f0))
    @test JuliaFunE2E._image_hash(shuffled)!=JuliaFunE2E._image_hash(image)
    @test JuliaFunE2E._image_hash(shuffled)==JuliaFunE2E._image_hash(reshape(x,64,40,3))
    data=(images=cat(image,shuffled;dims=4),speeds=Float32[2,2],labels=zeros(Float32,2,2),
        commands=Float32[1 0;0 0;0 1],split=:train)
    result=fit_visual_policy!(model,data;epochs=1,batchsize=2,flip_augmentation=true)
    @test result.first_cnn_gradient_norm>0
    @test result.cnn_weight_change>0
    @test_throws DimensionMismatch fit_visual_policy!(VisualDrivingPolicy(),data;epochs=1)
    @test_throws ArgumentError fit_visual_policy!(model,merge(data,(split=:test,));epochs=1)
end

end # module
