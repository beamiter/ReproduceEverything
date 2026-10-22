module MinimalFitTests
using Test
include("run_carla_minimal_fit.jl")
@testset "minimal-fit thresholds and actual gradient helpers" begin
    good=Dict("loss"=>1e-5,"steer_mae"=>.001,"steer_max"=>.01,"drive_mae"=>.01,"drive_max"=>.03,"wrong_sign"=>0)
    @test fit_passed(good)
    @test !fit_passed(merge(good,Dict("steer_max"=>.03)))
    @test !fit_passed(merge(good,Dict("drive_max"=>.1)))
    @test !fit_passed(merge(good,Dict("wrong_sign"=>1)))
    @test minimal_fit_main(["--help"])===nothing
    @test_throws ErrorException minimal_fit_main(["--unknown","x"])
    @test_throws ErrorException minimal_fit_main(String[])
    Random.seed!(66551);m=VisualDrivingPolicy(navigation=true)
    x=fill(.3f0,64,40,3,1);v=Float32[1];c=reshape(Float32[0,1,0],3,1);y=reshape(Float32[-.2,.4],2,1)
    loss,g=Flux.withgradient(z->JuliaFunE2E._visual_loss(z,x,v,y,c),m)
    @test length(fit_parameter_vector(m))==36626
    @test length(fit_parameter_vector(g[1]))==36626
    @test all(isfinite,fit_parameter_vector(g[1]))
    for p in Flux.trainables(m);fill!(p,0);end
    @test JuliaFunE2E._visual_loss(m,x,v,y,c)≈.5f0*.2f0^2+.02f0*.4f0^2 atol=1e-7
    @test fieldnames(RouteObservation)==(:image,:speed,:command)
end
end
