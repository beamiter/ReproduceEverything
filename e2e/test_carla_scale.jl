module ScaleTests
using Test
include("run_carla_scale.jl")
@testset "scale diagnostics preserve per-side gates and original loss" begin
    p=Float32[-.1 .2;.3 .4];y=Float32[-.11 .21;.31 .42]
    a=scale_output_metrics(p,y)
    @test a["loss"]≈mean(abs2,reshape(Float32[1,.2],2,1).*(p.-y))
    @test scale_output_metrics(p,y,Int[])["samples"]==0
    @test scale_output_metrics(p,y,[1])["samples"]==1
    good=Dict("loss"=>1e-5,"steer_mae"=>.001,"steer_max"=>.01,"drive_mae"=>.01,"drive_max"=>.02,"wrong_sign"=>0)
    @test fit_passed(good) && !fit_passed(merge(good,Dict("steer_mae"=>.006)))
    @test scale_main(["--help"])===nothing
    @test_throws ErrorException scale_main(String[])
    @test_throws ErrorException scale_main(["--action","unknown"])
    @test_throws ErrorException scale_main(["--action","train","--output",tempname()])
end
end
