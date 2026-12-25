using Test, Flux, Random

@testset "Continuous SQIL replays SAC after balanced relabeling" begin
    demos = (states=Float32[1 -1],actions=Float32[0.5 -0.5],rewards=[-20,40],
             next_states=Float32[2 NaN],terminated=[false,true])
    # Include a duplicate state-action pair with the opposite label.
    history = (;demos...,actions=Float32[0.5 1],terminated=trues(2),next_states=fill(NaN32,1,2))
    batch = continuous_sqil_batch(demos,history)
    @test batch.rewards == [1,1,0,0]
    @test batch.states == Float32[1 -1 1 -1]
    @test batch.actions == Float32[0.5 -0.5 0.5 1]
    @test batch.terminated == [false,true,true,true]
    @test demos.rewards == history.rewards == [-20,40]
    actor = Dense(zeros(Float32,2,1),false)
    agent = SACAgent(actor,Dense(Float32[1 0.5],false),Dense(Float32[1 -0.25],false);
                     discount=0.5,tau=0.25,alpha=0.2)
    replica = deepcopy(agent)
    old = deepcopy(agent)
    rng = MersenneTwister(370)
    probe = copy(rng)
    sample = sac_sample(zeros(Float32,2,1),randn(probe,Float32,1,1))
    a = only(sample.actions)
    y = 1 + 0.5*(min(2+0.5a,2-0.25a)-0.2*only(sample.logprobs))
    report = continuous_sqil_update!(agent,demos,history;rng)
    @test report.targets ≈ [y,1,0,0]
    @test report.rewards == batch.rewards
    plain = sac_update!(replica,batch...;rng=MersenneTwister(370))
    @test all(k -> report[k] == plain[k],keys(plain))
    @test agent.actor.weight == replica.actor.weight != old.actor.weight
    for i in 1:2
        @test agent.critics[i].weight == replica.critics[i].weight != old.critics[i].weight
        @test agent.target_critics[i].weight ≈ 0.75 .* old.critics[i].weight .+ 0.25 .* agent.critics[i].weight
    end
    small = (states=ones(1,1),actions=zeros(1,1),next_states=ones(1,1),terminated=[true])
    @test_throws DimensionMismatch continuous_sqil_batch(demos,small)
    @test_throws DimensionMismatch continuous_sqil_batch(demos,(;history...,actions=zeros(2,2)))
    @test_throws ArgumentError continuous_sqil_batch(demos,(;history...,actions=[0 2]))
    @test_throws ArgumentError continuous_sqil_batch(demos,(;history...,terminated=[0,2]))
    bad = (;demos...,next_states=fill(NaN32,1,2))
    @test_throws ArgumentError continuous_sqil_update!(agent,bad,history;rng)
    @test agent.actor.weight == replica.actor.weight
end

@testset "Continuous GAIL updated rewards, episode boundaries and PPO" begin
    model = (actor=Dense(zeros(Float32,2,1),false),value=Dense(zeros(Float32,1,1),false))
    d = Dense(zeros(Float32,1,2),false)
    opt = Flux.setup(Descent(0.01f0),model)
    dopt = Flux.setup(Descent(0.4f0),d)
    expert = (states=ones(Float32,1,2),actions=ones(Float32,1,2))
    latent = atanh.([0. -0.5 0.5])
    rollout = (states=ones(Float32,1,3),pre_tanh=latent,terminated=[false,true,true])
    runstep(data;kwargs...) = continuous_gail_update!(model,d,opt,dopt,expert,data;
        discount=0.5,rng=MersenneTwister(80),kwargs...)
    @test_throws ArgumentError runstep((;rollout...,terminated=falses(3)))
    @test_throws ArgumentError runstep((;rollout...,pre_tanh=fill(Inf,1,3)))
    @test_throws DimensionMismatch runstep((;rollout...,pre_tanh=zeros(2,3)))
    @test_throws ArgumentError runstep(rollout;epochs=0)
    @test_throws ArgumentError runstep(rollout;entropy_coefficient=-1)
    @test_throws ArgumentError continuous_gail_update!(model,model.actor,opt,dopt,expert,rollout)
    @test iszero(d.weight) && iszero(model.actor.weight) && iszero(model.value.weight)
    # At zero logits the class-balanced gradient is (0,-1/4) even
    # though there are two expert and three learner transitions.
    out = runstep(rollout;epochs=1)
    @test out.discriminator_loss ≈ log(2)
    @test d.weight ≈ Float32[0 0.1] atol=1e-7
    r = log1p.(exp.([0.,-0.05,0.05]))
    @test out.rewards ≈ r atol=1e-7
    @test out.returns ≈ [r[1]+0.5r[2],r[2],r[3]] atol=1e-6
    @test out.ppo.updates == 1 && out.ppo.initial.approximate_kl ≈ 0
    @test out.ppo.initial.policy_loss ≈ -sum(Float64.(out.returns))/3
    @test model.actor.weight[1] > 0 && model.value.weight[1] > 0
    saturated = Dense(Float32[0 1000],false)
    @test continuous_gail_rewards(saturated,expert.states,Float32[-1 1]) ≈ [0,1000]
end
