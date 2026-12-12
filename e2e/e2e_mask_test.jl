module E2EMaskTests

using Test, Flux, Random, LinearAlgebra
include("load_runtime.jl")
using .JuliaFunE2E
const E2E = JuliaFunE2E
const RNG = MersenneTwister(20261021)

function finite_model_gradient(f, model)
    loss, gradient = Flux.withgradient(f, model)
    ok = isfinite(loss)
    Flux.fmapstructure(gradient[1]) do leaf
        leaf isa AbstractArray{<:AbstractFloat} && (ok &= all(isfinite, leaf))
        leaf
    end
    return ok
end

@testset "E2E mask and causal regressions" begin
    @testset "Trajectory padding is absent before projection and pooling" begin
        model = TrajectoryEncoder(; feat_dim=4, out_dim=8, nheads=2, dim_feedforward=16)
        Flux.testmode!(model)
        history = randn(RNG, Float32, 2, 4, 2)
        velocity = randn(RNG, Float32, 2, 4, 2)
        theta = randn(RNG, Float32, 1, 4, 2)
        mask = reshape(Bool[0,1,1,1, 0,0,0,0], 1, 4, 2)
        clean = model(history, velocity, theta, mask)
        padded_h = ifelse.(mask, history, NaN32)
        padded_v = ifelse.(mask, velocity, Inf32)
        padded_t = ifelse.(mask, theta, -Inf32)
        result = model(padded_h, padded_v, padded_t, mask)
        @test all(isfinite, result)
        @test result ≈ clean
        @test all(iszero, result[:, :, 2])
        @test finite_model_gradient(m -> sum(abs2, m(padded_h,padded_v,padded_t,mask)), model)
        gh, gv, gt = Flux.gradient((h,v,t) -> sum(abs2, model(h,v,t,mask)), padded_h,padded_v,padded_t)
        @test all(isfinite, gh) && all(isfinite, gv) && all(isfinite, gt)
        @test all(iszero, ifelse.(mask, 0f0, gh))
        @test all(iszero, ifelse.(mask, 0f0, gv))
        @test all(iszero, ifelse.(mask, 0f0, gt))
        @test_throws ArgumentError model(fill(NaN32,size(history)),velocity,theta,mask)
        @test_throws ArgumentError model(history,velocity,theta,fill(0.5f0,size(mask)))
        @test_throws DimensionMismatch model(history,velocity,theta,ones(1,3,2))
        @test E2E.compute_temporal_positions(reshape(Bool[0,1,0,1],1,4,1),0.2f0) ≈
            reshape(Float32[0,-0.4,0,0],1,4,1)
        @test E2E.compute_temporal_positions(reshape(Bool[1,1,0,0],1,4,1),0.2f0) ≈
            reshape(Float32[-0.2,0,0,0],1,4,1)
        @test all(iszero,E2E.compute_temporal_positions(falses(1,4,1),0.2f0))
    end

    @testset "Attention visibility and entirely absent keys" begin
        attention = MultiHeadCrossAttention(8,2;dropout_rate=0)
        Flux.testmode!(attention)
        query = randn(RNG,Float32,8,2,2)
        source = randn(RNG,Float32,8,3,2)
        valid = reshape(Bool[0,1,1, 0,0,0],1,3,2)
        padded = ifelse.(valid,source,NaN32)
        out, weights = attention(query,padded;key_valid=valid,return_attn=true)
        @test all(isfinite,out) && all(isfinite,weights)
        @test out ≈ attention(query,source;key_valid=valid)
        @test all(iszero,out[:,:,2]) && all(iszero,weights[:,:,:,2])
        @test all(iszero,weights[1,:,:,1])
        @test all(isapprox.(sum(weights[:,:,:,1];dims=1),1f0))
        @test finite_model_gradient(a -> sum(abs2,a(query,padded;key_valid=valid)),attention)
        gs = only(Flux.gradient(s -> sum(abs2,attention(query,s;key_valid=valid)),padded))
        @test all(isfinite,gs)
        @test all(iszero,ifelse.(valid,0f0,gs))
    end

    @testset "Temporal masks, timestamps, and current-only fallback" begin
        geom = BEVGeometry(;bev_h=2,bev_w=2)
        kvgen = TemporalKVGenerator(geom;embed_dim=8)
        transformer = TemporalTransformer(8,2,0;grid_size=4,ffn_hidden=16,dropout=0)
        Flux.testmode!(transformer)
        features = randn(RNG,Float32,8,4,3,2)
        poses = repeat(reshape(Matrix{Float32}(I,4,4),4,4,1,1),1,1,3,2)
        times = Float32[1 1;2 2;3 3] .* 1f5
        valid = Bool[0 0;1 0;1 1]
        padded_features = ifelse.(reshape(valid,1,1,3,2),features,NaN32)
        padded_poses = ifelse.(reshape(valid,1,1,3,2),poses,Inf32)
        padded_times = ifelse.(valid,times,NaN32)
        baseline = kvgen(features,poses,times;frame_valid=valid)
        kv = kvgen(padded_features,padded_poses,padded_times;frame_valid=valid)
        @test all(isfinite,kv)
        @test kv ≈ baseline
        @test all(iszero,ifelse.(reshape(valid,1,1,3,2),0f0,reshape(kv,8,4,3,2)))
        out = transformer(kv;frame_valid=valid)
        @test all(isfinite,out) && size(out)==(8,4,2)
        padded_kv = reshape(ifelse.(reshape(valid,1,1,3,2),reshape(kv,8,4,3,2),NaN32),8,12,2)
        @test transformer(padded_kv;frame_valid=valid) ≈ out
        @test transformer(reshape(features,8,12,2)) ≈ transformer(reshape(features,8,12,2);frame_valid=trues(3,2))
        @test finite_model_gradient(m -> sum(abs2,m(padded_kv;frame_valid=valid)),transformer)
        @test finite_model_gradient(m -> sum(abs2,m(padded_features,padded_poses,padded_times;frame_valid=valid)),kvgen)
        gradient = only(Flux.gradient(x -> sum(abs2,transformer(x;frame_valid=valid)),padded_kv))
        @test all(isfinite,gradient)
        @test all(iszero,ifelse.(reshape(valid,1,1,3,2),0f0,reshape(gradient,8,4,3,2)))
        @test_throws ArgumentError transformer(kv;frame_valid=Bool[1 1;1 1;0 1])
        @test_throws DimensionMismatch transformer(kv;frame_valid=trues(2,2))
        @test_throws ArgumentError kvgen(features,poses,Float32[1 1;4 2;3 3];frame_valid=valid)
        @test_throws ArgumentError kvgen(features,poses,Float32[1 1;3 2;3 3];frame_valid=valid)
        @test_throws ArgumentError kvgen(features,poses,Float32[1 1;NaN 2;3 3];frame_valid=valid)
        # Invalid future/duplicate times are deliberately irrelevant.
        @test all(isfinite,kvgen(features,poses,Float32[99 99;2 99;3 3];frame_valid=valid))
    end

    @testset "Per-frame camera and video padding cannot change BEV" begin
        model = local_driving_pipeline(;rng=RNG)
        Flux.testmode!(model)
        batch = synthetic_driving_batch(model; rng=RNG)
        camera = repeat(reshape(batch.cam_feat,2,2,4,1,1,4),1,1,1,1,2,1)
        weights = repeat(reshape(batch.cam_content_weights,4,8,1,4),1,1,2,1)
        valid = Bool[0 1 0 1;1 1 1 1]
        poisoned_camera = ifelse.(reshape(valid,1,1,1,1,2,4),camera,NaN32)
        poisoned_weights = ifelse.(reshape(valid,1,1,2,4),weights,Inf32)
        poisoned_pose = ifelse.(reshape(valid,1,1,2,4),batch.egopose,NaN32)
        poisoned_time = ifelse.(valid,batch.timestamp,NaN32)
        camera_plan(cam,w,p,t) = plan_features(model,cam,w,p,t,batch.sdmap_feat;frame_valid=valid,with_queries=false).plan_bev
        expected = camera_plan(camera,weights,batch.egopose,batch.timestamp)
        observed = camera_plan(poisoned_camera,poisoned_weights,poisoned_pose,poisoned_time)
        @test all(isfinite,observed)
        @test observed ≈ expected
        @test finite_model_gradient(m -> sum(abs2,plan_features(m,poisoned_camera,poisoned_weights,
            poisoned_pose,poisoned_time,batch.sdmap_feat;frame_valid=valid,with_queries=false).plan_bev),model)
        video = randn(RNG,Float32,16,4,2,4)
        poisoned_video = ifelse.(reshape(valid,1,1,2,4),video,NaN32)
        video_plan(v) = plan_features(model,batch.cam_feat,batch.cam_content_weights,
            poisoned_pose,poisoned_time,batch.sdmap_feat;video_tokens=v,frame_valid=valid,with_queries=false).plan_bev
        @test all(isfinite,video_plan(poisoned_video))
        @test video_plan(poisoned_video) ≈ video_plan(video)
        @test_throws ArgumentError plan_features(model,batch.cam_feat,batch.cam_content_weights,
            batch.egopose,batch.timestamp[[2,1],:],batch.sdmap_feat)
        @test_throws ArgumentError camera_plan(fill(NaN32,size(camera)),weights,batch.egopose,batch.timestamp)
    end

    @testset "Teacher forcing cannot see current or future action labels" begin
        decoder = ActionDecoder(8,4,2;rng=RNG)
        Flux.testmode!(decoder)
        context = randn(RNG,Float32,8,3,2)
        actions = randn(RNG,Float32,2,4,2)
        baseline = teacher_forced_actions(decoder,context,actions)
        for step in 1:4
            changed = copy(actions)
            changed[:,step:end,:] .+= 100f0
            result = teacher_forced_actions(decoder,context,changed)
            @test result[:,1:step,:] ≈ baseline[:,1:step,:]
        end
    end
end

end # module
