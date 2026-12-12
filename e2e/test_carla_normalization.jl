module CameraNormalizationTests
using Test,Random,Flux,Serialization
include("load_runtime.jl");using .JuliaFunE2E
@testset "camera normalization keeps the public boundary and train/infer transform" begin
    Random.seed!(79);pixels=.2f0.+.6f0.*rand(Float32,64,40,3,4);copy_pixels=copy(pixels)
    normalized=normalize_camera_contrast(pixels)
    @test size(normalized)==size(pixels) && all(x->0<=x<=1,normalized)
    @test pixels==copy_pixels
    @test maximum(abs.(normalize_camera_contrast(.7f0.*pixels.+.1f0).-normalized))<2f-6
    @test maximum(abs.(normalize_camera_contrast(pixels[:,:,:,1]).-normalized[:,:,:,1]))<2f-6
    @test normalize_camera_contrast(zeros(Float32,64,40,3))==fill(.5f0,64,40,3)
    @test_throws ArgumentError normalize_camera_contrast(fill(NaN32,64,40,3))
    @test_throws DimensionMismatch normalize_camera_contrast(zeros(Float32,32,20,3))
    model=VisualDrivingPolicy(;navigation=true);wrapped=ContrastNormalizedPolicy(model)
    obs=route_observation(pixels[:,:,:,1],2.,2)
    @test route_policy_control(wrapped,obs)==route_policy_control(model,route_observation(normalized[:,:,:,1],2.,2))
    @test fieldnames(RouteObservation)==(:image,:speed,:command)
    @test policy_network_image(model,obs.image)===obs.image
    io=IOBuffer();serialize(io,wrapped);seekstart(io)
    @test route_policy_control(deserialize(io),obs)==route_policy_control(wrapped,obs)
    data=(images=pixels,speeds=fill(2f0,4),labels=Float32[-.2 .2 -.1 .1;.2 .2 .2 .2],commands=repeat(Float32[0,1,0],1,4),split=:train)
    source=Ref{Any}();seen=Ref(false)
    before=(epoch,ids,x)->(source[]=copy(x))
    after=(epoch,ids,x)->(seen[]=x==normalize_camera_contrast(source[]))
    result=fit_visual_policy!(model,data;epochs=1,batchsize=4,photometric_augmentation=true,input_transform=normalize_camera_contrast,batch_audit=before,network_audit=after)
    @test seen[]
    @test result.first_cnn_gradient_norm>0 && result.cnn_weight_change>0
    @test_throws ErrorException audit_curve_episode!(nothing,model,"unused";case_id="right_center",seed=1,driver=:other)
    @test_throws ErrorException audit_curve_episode!(nothing,model,"unused";case_id="right_center",seed=1,driver=:teacher,maxsteps=161)
end
end
module CameraCLIContracts
using Test
include("run_carla_normalization.jl");include("run_carla_right_audit.jl")
@testset "camera audit and normalization CLI fail before connecting" begin
    @test normalization_main(["--help"])===nothing
    @test_throws ErrorException normalization_main(["--arm","other"])
    @test_throws ErrorException normalization_main(["--unknown","x"])
    @test right_audit_main(["--help"])===nothing
    @test_throws ErrorException right_audit_main(["--unknown","x"])
end
end
