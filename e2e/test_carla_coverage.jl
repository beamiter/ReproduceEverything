module CoverageTests
using Test
include("run_carla_coverage.jl")
@testset "read-only layer path matches public image policy" begin
    @test coverage_main(["--help"])===nothing
    @test_throws ErrorException coverage_main(String[])
    @test_throws ErrorException coverage_main(["--unknown","x"])
    Random.seed!(61901);model=VisualDrivingPolicy(navigation=true);before=fit_parameter_hash(model)
    images=rand(Float32,64,40,3,3);original_images=copy(images);speeds=Float32[1,2,3];commands=repeat(reshape(Float32[0,1,0],3,1),1,3)
    f=coverage_features(model,images,speeds,commands)
    @test f["actions"]==visual_actions(model,images,speeds,commands)
    @test [size(f[k],1) for k in ("conv1","conv2","conv3","dense48","head32","actions")]==[5120,2560,640,48,32,2]
    @test all(size(v,2)==3 for v in values(f))
    @test fit_parameter_hash(model)==before
    @test images==original_images
end
end
