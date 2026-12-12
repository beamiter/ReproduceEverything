module E2EContractTests
using Test, Flux, Random
include("load_runtime.jl")
using .JuliaFunE2E

@testset "Driving inference contracts" begin
    history = reshape(Float32[1,2, 3,4, 5,6],2,3,1)
    velocity = reshape(Float32[3,4, 0,2, 5,12],2,3,1)
    theta = reshape(Float32[0.1,0.2,0.3],1,3,1)
    mask = reshape(Bool[1,1,0],1,3,1)
    padded = ifelse.(mask,history,NaN32)
    state = latest_driving_state(padded,ifelse.(mask,velocity,Inf32),ifelse.(mask,theta,NaN32),mask)
    @test size(state) == (4,1)
    @test vec(state) ≈ Float32[3,4,0.2,2]
    @test_throws ArgumentError latest_driving_state(history,velocity,theta,falses(1,3,1))
    @test_throws ArgumentError latest_driving_state(history,velocity,theta,fill(0.5f0,1,3,1))
    @test_throws ArgumentError latest_driving_state(fill(NaN32,2,3,1),velocity,theta,mask)
    @test_throws DimensionMismatch latest_driving_state(history,velocity,theta,ones(1,2,1))
    @test_throws ArgumentError rollout_actions(fill(NaN32,2,2,1))
    @test_throws ArgumentError rollout_actions(zeros(Float32,2,0,1))
    @test_throws ArgumentError rollout_actions(zeros(Float32,2,2,1);state0=fill(Inf32,4,1))

    Random.seed!(20261021)
    pipe = local_driving_pipeline(;rng=MersenneTwister(12))
    Flux.testmode!(pipe)
    batch = synthetic_driving_batch(pipe;rng=MersenneTwister(12))
    prediction = infer_driving(pipe,batch)
    initial = latest_driving_state(batch.history,batch.velocity,batch.theta,batch.hist_mask)
    expected = rollout_actions(prediction["actions"];state0=initial,
        kinematics=BicycleKinematics(dt=pipe.dt,wheelbase=pipe.wheelbase))
    @test prediction["initial_state"] ≈ initial
    @test prediction["trajectory"] ≈ expected.xy
    @test prediction["speed"] ≈ expected.speed
    @test prediction["heading"] ≈ expected.heading
    @test prediction["trajectory"][1,1,:] ≈ initial[1,:] .+ pipe.dt .* initial[4,:]
    # Ground truth is excluded by _call_batch outside imitation mode.
    changed = DrivingBatch(batch.cam_feat,batch.cam_content_weights,batch.egopose,batch.timestamp,
        batch.sdmap_feat,batch.agent_feats,batch.static_feats,batch.tfl_feats,
        batch.history,batch.velocity,batch.theta,batch.hist_mask,batch.route_ids,
        fill(NaN32,size(batch.gt_actions)),fill(Inf32,size(batch.gt_xy)),batch.kinds)
    other = infer_driving(pipe,changed)
    @test other["actions"] == prediction["actions"]
    @test other["trajectory"] == prediction["trajectory"]
    explicit = JuliaFunE2E._call_batch(pipe,batch;state0=zeros(Float32,4,4))
    @test all(iszero,explicit["initial_state"])
    @test explicit["trajectory"][1,1,:] == zeros(Float32,4)
    unknown = DrivingBatch(batch.cam_feat,batch.cam_content_weights,batch.egopose,batch.timestamp,
        batch.sdmap_feat,batch.agent_feats,batch.static_feats,batch.tfl_feats,
        fill(NaN32,size(batch.history)),fill(Inf32,size(batch.velocity)),fill(NaN32,size(batch.theta)),
        zeros(Float32,size(batch.hist_mask)),batch.route_ids,batch.gt_actions,batch.gt_xy,batch.kinds)
    @test_throws ArgumentError infer_driving(pipe,unknown)
    recovered = JuliaFunE2E._call_batch(pipe,unknown;state0=initial)
    @test all(isfinite,recovered["trajectory"])
    @test recovered["initial_state"] == initial
    frames = falses(size(batch.timestamp))
    frames[end,:] .= true
    current_only = JuliaFunE2E._call_batch(pipe,batch;frame_valid=frames)
    @test all(isfinite,current_only["actions"])
end
end
