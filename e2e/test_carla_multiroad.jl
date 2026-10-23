module CarlaMultiroadTests
using Test
include("run_carla_center_fit.jl")
@testset "straight-state failure is included in multiroad training diagnostics" begin
    Random.seed!(1200001);m=VisualDrivingPolicy(navigation=true);images=rand(Float32,64,40,3,6);speeds=fill(3f0,6);commands=repeat(Float32[0,1,0],1,6);labels=copy(visual_actions(m,images,speeds,commands));labels[1,5:6].+=.5f0
    data=(;images,speeds,commands,labels,sides=["left","left","right","right","straight","straight"],drivers=repeat(["teacher","learner"],3),high_error=falses(6));scores,_=scale_scores(m,data)
    @test scores["parts"]["straight"]["samples"]==2
    @test scores["parts"]["straight_teacher"]["samples"]==1
    @test scores["parts"]["left"]["steer_mae"]==scores["parts"]["right"]["steer_mae"]==0.
    @test !scores["strict_per_side_pass"]
end
end
