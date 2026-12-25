@testset "Model and return targets" begin
    @test_throws ArgumentError SVM._validate(TrainingConfig(horizon=0))
    @test_throws ArgumentError SVM._validate(TrainingConfig(gamma=1))
    v = Float32[0.5 0.25; 0.1 0.9]
    r = Float32[1 2; 4 6]
    d = Float32[0 0.5; 1 0]
    last = Float32[1, 2]
    @test gae_returns(v,last,r,d;gamma=0.5f0,lambda=1f0) ≈ [2.125 2.25; 4 7]
    @test gae_returns(v,last,r,d;gamma=0.5f0,lambda=0f0) ≈ [1.125 2.25; 4 7]
    @test_throws ArgumentError gae_returns(v,last,r,2d)
    @test_throws DimensionMismatch gae_returns(v,last[1:1],r,d)
    m = SVM._Moments(2)
    SVM._observe!(m, Float32[1 3; 2 4])
    SVM._observe!(m, reshape(Float32[5,6],2,1))
    @test m.mu ≈ [3,4]
    @test m.variance ≈ [8/3,8/3]
    x = reshape(Float32.(1:71),71,1)
    x[4:7] .= [1,0,0,0]
    task = SVM.GenCoordTask(29)
    @test SVM._full(x[1:36,:],x[37:71,:]) == x
    @test SVM._frame_window(x,1) == repeat(x,1,10)
    @test size(SVM.state_features(task,x)) == (68,1)
    @test size(SVM.policy_goal(task,x,reshape(SVM._frame_window(x,1),71,1,10)).critic) == (670,1)
    y = SVM.integrate_state(task,x,zeros(Float32,35,1))
    @test y[1:3] ≈ x[1:3]+0.02f0*x[37:39]
    @test y[37:end] == x[37:end]
end

if get(ENV,"SVM_TRAIN_TEST","0") == "1"
    @testset "Real PHP5 world model and actor-critic gradients" begin
        s = Simulator()
        try
            dir = joinpath(SVM.asset_root(),"php_g1_npz_split","train")
            file = first(filter(x -> startswith(basename(x),"low_step__"),readdir(dir;join=true)))
            clips = [load_clip(file,s.meta;variant=i) for i in 0:1]
            tr = Trainer(s;config=TrainingConfig(wm_steps=8,horizon=32))
            sampler = ReturnSampler([c.frames for c in clips]; horizon=8,max_step_reward=0.1)
            @test_throws ArgumentError train_iteration!(tr,s,clips[1:1])
            @test_throws ArgumentError train_iteration!(tr,s,fill(load_clip(file,s.meta),2))
            function weights()
                p = tr.actor.params
                [copy(w) for w in (p.motion.output.w,p.encoder.output.w,p.decoder.output.w,
                    p.cnn[1].w,tr.world.params.output.w,tr.critic.params.output.w)]
            end
            before = weights()
            metrics = train_iteration!(tr,s,clips;starts=[1,1],sampler)
            @test all(isfinite,metrics)
            @test 2 <= metrics.transitions <= 16 && 0 <= metrics.survival <= 1
            @test metrics.latent_bc > 0 && metrics.world > 0
            @test all(before .!= weights())
            @test sum(sampler.count) > 0
            p = vision_policy(tr)
            q = deserialize(IOBuffer((io=IOBuffer(); serialize(io,p); take!(io))))
            f(model) = policy_action(model,zeros(Float32,93,10),zeros(Float32,5046),1)
            @test all(isfinite,f(p)) && f(p) == f(q)
        finally
            close(s)
        end
    end
end
