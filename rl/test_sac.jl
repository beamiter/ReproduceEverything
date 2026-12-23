using Test, Flux, Random
using Statistics: mean

function sac_fixture(;kwargs...)
    actor = Dense(Float32[0.3 -0.5; 0.2 0.1; -0.1 -0.2; 0.2 -0.1],
                  Float32[0.1,-0.1,-0.5,-0.2])
    q1 = Dense(Float32[0.1 -0.5 0.3 -0.7],Float32[0.3])
    q2 = Dense(Float32[-0.6 0.2 -0.7 0.5],Float32[-0.1])
    return SACAgent(actor,q1,q2;kwargs...)
end

@testset "SAC reparameterization and tanh Jacobian" begin
    p = [0.2 -0.1; 0.7 0.5; -0.7 -0.4; -0.3 0.2]
    noise = [-0.5 0.3; -0.2 1.1]
    sample = sac_sample(p,noise)
    delta = exp.(p[3:4,:]) .* noise
    expected = tanh.(p[1:2,:] .+ delta)
    @test sample.actions ≈ expected
    direct = -0.5 .* (log(2π) .+ noise.^2) .- p[3:4,:] .- log.(1 .- expected.^2)
    @test sample.logprobs ≈ vec(sum(direct;dims=1)) atol=1e-12
    grad = only(Flux.gradient(p) do params
        draw = sac_sample(params,noise)
        sum(draw.logprobs) + 0.7 * sum(draw.actions)
    end)
    dmu = 2 .* expected .+ 0.7 .* (1 .- expected.^2)
    @test grad ≈ vcat(dmu, dmu .* delta .- 1) atol=1e-11

    # At these means a density evaluated through log(1-a²) would overflow.
    saturated = Float32[100 -100; -50 50]
    eps = zeros(Float32,1,2)
    draw = sac_sample(saturated,eps)
    @test draw.actions == Float32[1 -1]
    @test draw.logprobs ≈ 200 .- 2log(2) .- 0.5log(2π) .- [-20,2] rtol=1e-6
    @test only(Flux.gradient(x -> sum(sac_sample(x,eps).logprobs),saturated)) ≈ Float32[2 -2;0 0]
    @test_throws DimensionMismatch sac_sample(p,noise[:,1:1])
    @test_throws DimensionMismatch sac_sample(p[1:3,:],noise)
    @test_throws ArgumentError sac_sample(p,fill(Inf,2,2))
    @test_throws ArgumentError sac_sample(fill(NaN,4,2),noise)
end

@testset "SAC actions, target masking and input checks" begin
    agent = sac_fixture()
    x = Float32[-1 0 1; 0.2 -0.1 0.7]
    rng = MersenneTwister(13)
    replay = copy(rng)
    @test sac_action(agent,x;deterministic=true,rng) == tanh.(agent.actor(x)[1:2,:])
    a = sac_action(agent,x;rng)
    @test a == sac_sample(agent.actor(x),randn(replay,Float32,2,3)).actions
    @test rand(rng)==rand(replay)
    @test size(a)==(2,3) && all(v -> -1<=v<=1,a)
    @test_throws ArgumentError sac_action(agent,fill(Inf,2,2))
    @test_throws DimensionMismatch sac_action(agent,ones(2))
    @test_throws ArgumentError SACAgent(agent.actor,agent.critics[1],agent.critics[1])
    for invalid in ((;discount=1.1),(;tau=0.0),(;alpha=-1),(;critic_lr=0),
                    (;alpha_lr=NaN),(;actor_lr=-1),(;automatic_entropy=true,target_entropy=Inf),
                    (;target_entropy=1))
        @test_throws ArgumentError sac_fixture(;invalid...)
    end
    y = sac_targets([1 2 3],[0,1,0],Float32[2 NaN 8],[4,Inf,5],[-1,-Inf,2];
                    discount=0.5,alpha=0.25)
    @test y == Float32[2.125,2,5.25]
    # Discounting can bring a wide entropy-adjusted Q back into Float32.
    wide = ([0], [false], [3f38], [3f38], [-2f38])
    @test sac_targets(wide...; discount=0.5, alpha=1) ≈ [2.5f38]
    @test_throws ArgumentError sac_targets(wide...; discount=1, alpha=1)
    @test sac_targets([1],[false],[NaN],[Inf],[NaN];discount=0)==Float32[1]
    @test_throws ArgumentError sac_targets([1],[0.2],[2],[3],[0])
    @test_throws ArgumentError sac_targets([1],[false],[Inf],[3],[0])
    @test_throws ArgumentError sac_targets([1],[false],[1],[2],[NaN])
    @test_throws DimensionMismatch sac_targets([1],[0],[2,3],[2],[0])
end

@testset "SAC twin critics, joint actor gradient, Polyak and temperature" begin
    x = Float32[-1 0 1 0.2; 0.2 -0.1 0.7 1]
    a = Float32[1 -1 0.3 0.25; 0 -0.8 0.6 -0.4]
    r = Float32[0.1,-0.5,1,0.2]
    done = Bool[0,1,0,1]
    xnext = Float32[1 NaN 0.8 Inf; 0 NaN -0.1 Inf]
    active = xnext[:,.!done]
    agent = sac_fixture(;alpha=0.25,tau=0.25,discount=0.9)
    @test agent.target_critics[1] !== agent.critics[1] && agent.target_critics[2] !== agent.critics[2]
    agent.target_critics[1].bias .-= 0.5f0
    agent.target_critics[2].bias .+= 0.4f0
    initial = deepcopy(agent)
    replica = deepcopy(agent)
    rng = MersenneTwister(112)
    replay = copy(rng)
    probe = copy(rng)
    next_sample = sac_sample(agent.actor(active),randn(probe,Float32,2,2))
    next_input = vcat(active,next_sample.actions)
    qnext = vec(min.(agent.target_critics[1](next_input),agent.target_critics[2](next_input)))
    y = copy(r)
    y[.!done] .+= 0.9f0 .* (qnext .- 0.25f0 .* next_sample.logprobs)
    noise = randn(probe,Float32,2,4)
    sample = sac_sample(agent.actor(x),noise)
    policy_input = vcat(x,sample.actions)
    q1,q2 = map(c -> c(policy_input),agent.critics)
    q = vec(min.(q1,q2))
    stats = sac_update!(agent,x,a,r,xnext,done;rng)
    @test stats == sac_update!(replica,x,a,permutedims(r),xnext,done;rng=replay)
    @test rand(rng)==rand(probe)==rand(replay)
    @test stats.targets ≈ y
    @test stats.critic1_loss ≈ mean(abs2,vec(initial.critics[1](vcat(x,a))) .- y)
    @test stats.critic2_loss ≈ mean(abs2,vec(initial.critics[2](vcat(x,a))) .- y)
    @test stats.actor_loss ≈ mean(0.25f0 .* sample.logprobs .- q)
    @test stats.entropy ≈ -mean(sample.logprobs)
    @test stats.alpha==sac_temperature(agent)==0.25f0
    # For linear critics dQ/da is known at every draw. The first Adam
    # step must oppose the gradient through both Q and the log density.
    w1,w2 = map(c -> vec(c.weight[1,3:4]),initial.critics)
    slope = ifelse.(q1 .< q2,w1,w2)
    dmu = 0.5f0 .* sample.actions .- slope .* (1 .- sample.actions.^2)
    delta = exp.(initial.actor(x)[3:4,:]) .* noise
    dout = vcat(dmu,dmu .* delta .- 0.25f0)
    @test sign.(initial.actor.weight .- agent.actor.weight) == sign.(dout * x')
    @test sign.(initial.actor.bias .- agent.actor.bias) == sign.(vec(sum(dout;dims=2)))
    for (old,new,duplicate) in zip((initial.actor,initial.critics...),
                                    (agent.actor,agent.critics...),
                                    (replica.actor,replica.critics...))
        @test Flux.trainables(new) != Flux.trainables(old)
        @test Flux.trainables(new) == Flux.trainables(duplicate)
    end
    for (old,new,target) in zip(initial.target_critics,agent.critics,agent.target_critics)
        for (u,v,w) in zip(Flux.trainables(old),Flux.trainables(new),Flux.trainables(target))
            @test w ≈ 0.75f0 .* u .+ 0.25f0 .* v
        end
    end
    @test sac_update!(agent,x,a,r,xnext,done;rng)==sac_update!(replica,x,a,r,xnext,done;rng=replay)
    for target in (nothing,-10f0,10f0)
        auto = sac_fixture(;automatic_entropy=true,target_entropy=target)
        before = sac_temperature(auto)
        tuned = sac_update!(auto,x,a,r,fill(NaN32,size(x)),trues(4);rng=MersenneTwister(94))
        @test tuned.targets == r
        @test tuned.alpha == sac_temperature(auto)
        @test sign(tuned.alpha-before)==sign(something(target,-2)-tuned.entropy)
    end
    saved = deepcopy(agent)
    @test_throws ArgumentError sac_update!(agent,x,a,r,xnext,falses(4);rng)
    @test_throws ArgumentError sac_update!(agent,x,2a,r,xnext,done;rng)
    @test_throws DimensionMismatch sac_update!(agent,x,a[1:1,:],r,xnext,done;rng)
    @test agent.actor_opt==saved.actor_opt && agent.critic_opt==saved.critic_opt
    @test Flux.trainables(agent.actor)==Flux.trainables(saved.actor)
end
