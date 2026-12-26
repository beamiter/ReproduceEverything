using Random

@testset "Contiguous replay and checkpointing" begin
    t = ControlTask("cartpole-balance")
    replay = SequenceReplay(t;capacity=2)
    rng = Xoshiro(99)
    @test isempty(replay.episodes)
    @test_throws ArgumentError sample_batch(rng,replay,1,2)
    @test_throws ArgumentError SequenceReplay(t;capacity=0)
    obs = repeat(reshape(Float32.(1:6),1,:),t.obs,1)
    actions = reshape(Float32.(1:5)./10,1,:)
    rewards = Float32.(1:5)
    @test_throws DimensionMismatch record!(replay,obs,actions,rewards[1:4])
    @test_throws ArgumentError record!(replay,obs,actions.+2,rewards)
    record!(replay,obs,actions,rewards;terminal=true)
    record!(replay,obs.+10,actions,rewards)
    @test length(replay)==10
    @test_throws ArgumentError sample_batch(rng,replay,2,6)
    b = sample_batch(rng,replay,256,3)
    @test all(diff(b.obs;dims=3).==1)
    @test all(10f0 .* b.actions[1,:,:] .≈ b.rewards)
    @test !any(b.terminal[:,1:2])
    @test b.terminal[:,3]==(b.obs[1,:,end].==6)
    @test any(b.terminal[:,end])
    obs .= 0
    @test all(replay.episodes[1].obs .>0) # replay owns its data
    record!(replay,zeros(t.obs,2),zeros(1,1),[0])
    @test length(replay)==6
    @test all(sample_batch(rng,replay,8,3).obs .> 10)

    mktempdir() do dir
        s = Trainer(t;seed=17,hidden=16,latent=8,capacity=2)
        record!(s.replay,obs,actions,rewards)
        TDMPC2.replay_update!(s,4,2)
        a = joinpath(dir,"state.jls")
        p = joinpath(dir,"model.tdm")
        save_training(a,s)
        restored = load_training(a)
        @test restored.learner.steps==1
        @test TDMPC2.replay_update!(s,4,2)==TDMPC2.replay_update!(restored,4,2)
        @test s.learner.model.actor[2].weight==restored.learner.model.actor[2].weight
        save_policy(p,s.learner)
        m = load_policy(p)
        @test m.name==Symbol(t.name)
        for field in (:encoder,:dynamics,:actor,:reward)
            for (l,r) in zip(getfield(m,field),getfield(s.learner.model,field))
                @test TDMPC2._tensors(l)==TDMPC2._tensors(r)
            end
        end
        @test m.critics[2][end].weight==s.learner.model.critics[2][end].weight
        bytes = read(p)
        bytes[end] ⊻= 0x01
        write(p,bytes)
        @test_throws ErrorException load_policy(p)
        if isfile(TDMPC2.LIB)
            cfg = PlanConfig(samples=8,elites=2,policy=1,horizon=2,iterations=2)
            kwargs = (;steps=5,updates=2,batch=4,warmup=1,config=cfg)
            @test_throws ArgumentError train_episode!(s;steps=2,horizon=3)
            @test train_episode!(s;kwargs...)==train_episode!(restored;kwargs...)
            save_training(a,s)
            next = train_episode!(s;kwargs...)
            @test next.behavior=="mppi" && next.episode==2 && next.decisions==10
            @test train_episode!(load_training(a);kwargs...)==next
            @test s.learner.steps==6
            @test length(s.replay)==10
            @test !any(ep.terminal for ep in s.replay.episodes)
        end
    end
end

@testset "Random walker without official weights" begin
    if isfile(TDMPC2.LIB)
        t = ControlTask("walker-walk")
        l = Learner(t;seed=16,hidden=16,latent=8)
        ep = walk_mpc_rollout(;model=l.model,seed=103,steps=3,launch_candidates=1)
        @test ep.score==sum(ep.rewards)
        @test ep.actions[1]==vec(prior(l.model,t,encode(l.model,t,ep.observations[1])))
        @test ep.config.simulated==48
    end
end
