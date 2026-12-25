using Test, Flux, Random
using Statistics: mean

@testset "Continuous BCQ conditional posterior and analytic VAE derivatives" begin
    vae = (encoder=Dense([0.2 -0.3;0.1 0.4],false),decoder=Dense([0.5 0.7],false))
    x, a, noise = ones(1,1),fill(0.5,1,1),fill(0.8,1,1)
    mu, l = 0.05,0.3
    z = mu + exp(l)*0.8
    @test z > 0.5  # posterior must remain unclipped
    y = tanh(0.5+0.7z)
    out = continuous_bcq_vae_loss(vae,x,a,noise)
    @test out.reconstruction_loss ≈ (y-0.5)^2
    @test out.kl_loss ≈ (mu^2+exp(2l)-1-2l)/2
    @test out.loss ≈ out.reconstruction_loss + 0.5out.kl_loss
    grad = only(Flux.gradient(v -> continuous_bcq_vae_loss(v,x,a,noise).loss,vae))
    dy = 2(y-0.5)*(1-y^2)
    dmu = 0.7dy + 0.5mu
    dl = 0.7dy*(z-mu) + 0.5*(exp(2l)-1)
    @test grad.encoder.weight ≈ [dmu 0.5dmu; dl 0.5dl]
    @test grad.decoder.weight ≈ [dy z*dy]
    for (raw,clipped) in ((-100,-4),(100,15))
        vae.encoder.weight[2,:] .= [raw,0]
        stats = continuous_bcq_vae_loss(vae,x,a,noise)
        @test stats.kl_loss ≈ (mu^2+exp(2clipped)-1-2clipped)/2
    end
    @test_throws ArgumentError continuous_bcq_vae_loss(vae,x,a,noise;kl_weight=-1)
    @test_throws ArgumentError continuous_bcq_vae_loss(vae,x,a,fill(Inf,1,1))
    @test_throws DimensionMismatch continuous_bcq_vae_loss(vae,x,a,zeros(2,1))
end

function continuous_bcq_fixture(;kwargs...)
    encoder = Dense(Float32[0.1 0.2;0.2 -0.3],false)
    decoder = Dense(Float32[0.25 0.7],false)
    actor = Dense(Float32[0.2 -0.1],false)
    q1 = Dense(Float32[1 2],false)
    q2 = Dense(Float32[2 -1],false)
    agent = ContinuousBCQAgent(encoder,decoder,actor,q1,q2;latent_dim=1,kwargs...)
    agent.target_actor.weight .= Float32[-0.3 0.25]
    agent.target_critics[1].weight .= Float32[0.1 1]
    agent.target_critics[2].weight .= Float32[0.4 -1]
    return agent
end

@testset "Continuous BCQ candidate order, target mixture, ties and clipping" begin
    x = Float32[1 -1 0.5]
    k = 6
    for target in (false,true)
        agent = continuous_bcq_fixture(;phi=0.1)
        rng = MersenneTwister(290)
        probe = copy(rng)
        result = continuous_bcq_candidates(agent,x;samples=k,target,rng)
        @test size(result.actions) == size(result.base) == (1,k,3)
        @test size(result.scores) == (k,3)
        z = clamp.(randn(probe,Float32,1,k*3),-0.5f0,0.5f0)
        @test rand(rng) == rand(probe)
        for (j,s) in enumerate(x)
            b = tanh.(0.25s .+ 0.7 .* z[(j-1)*k+1:j*k])
            shift = target ? (-0.3s .+ 0.25 .* b) : (0.2s .- 0.1 .* b)
            a = b .+ 0.1 .* tanh.(shift)
            q1,q2 = 0.1s .+ a,0.4s .- a
            score = target ? 0.75 .* min.(q1,q2) .+ 0.25 .* max.(q1,q2) : s .+ 2 .* a
            @test result.base[1,:,j] ≈ b atol=1e-6
            @test result.actions[1,:,j] ≈ a atol=1e-6
            @test result.scores[:,j] ≈ score atol=1e-6
            @test result.indices[j] == argmax(score)
            @test result.selected[1,j] ≈ a[argmax(score)] atol=1e-6
        end
        if !target
            @test continuous_bcq_action(agent,x;samples=k,rng=MersenneTwister(290)) == result.selected
        end
    end
    agent = continuous_bcq_fixture()
    agent.vae.decoder.weight .= Float32[20 0]
    agent.actor.weight .= Float32[20 0]
    tied = continuous_bcq_candidates(agent,x;samples=3)
    @test tied.indices == [1,1,1]
    @test tied.selected == Float32[1 -1 1]
end

@testset "Continuous BCQ bootstraps, detached actions and simultaneous updates" begin
    agent = continuous_bcq_fixture(;discount=0.5,tau=0.25,phi=0.1)
    old = deepcopy(agent)
    x, a, r = Float32[1 -1 0.5],Float32[-1 0.8 0.1],Float32[1 2 -1]
    nx, done = Float32[0.6 NaN -0.2],[false,true,false]
    rng = MersenneTwister(943)
    probe = copy(rng)
    pool = continuous_bcq_candidates(old,nx[:,.!done];samples=5,target=true,rng=probe)
    y = vec(copy(r))
    y[.!done] .+= 0.5 .* vec(maximum(pool.scores;dims=1))
    posterior = randn(probe,Float32,1,3)
    vae = continuous_bcq_vae_loss(old.vae,x,a,posterior)
    z = clamp.(randn(probe,Float32,1,3),-0.5f0,0.5f0)
    base = tanh.(old.vae.decoder(vcat(x,z)))
    u = tanh.(old.actor(vcat(x,base)))
    stats = continuous_bcq_update!(agent,x,a,r,nx,done;samples=5,rng)
    @test rand(rng) == rand(probe)
    @test stats.targets ≈ y
    @test stats.vae_loss ≈ vae.loss
    @test stats.actor_loss ≈ -mean(x .+ 2 .* (base .+ 0.1 .* u)) atol=1e-6
    # Only online Q1's action slope enters the actor gradient. The first
    # Adam step opposes that gradient; neither critic receives it.
    actor_grad = (-0.2 .* (1 .- u.^2)) * vcat(x,base)'
    @test sign.(old.actor.weight .- agent.actor.weight) == sign.(actor_grad)
    for (i,q) in enumerate(old.critics)
        residual = q(vcat(x,a)) .- y'
        @test (stats.critic1_loss,stats.critic2_loss)[i] ≈ mean(abs2,residual) rtol=1e-5
        @test sign.(q.weight .- agent.critics[i].weight) == sign.(residual * vcat(x,a)')
    end
    for (before,current,target) in zip((old.target_actor,old.target_critics...),
                                       (agent.actor,agent.critics...),
                                       (agent.target_actor,agent.target_critics...))
        @test target.weight ≈ 0.75 .* before.weight .+ 0.25 .* current.weight
        @test target.weight !== current.weight
    end
    # Flipping Q1 changes the actor gradient but cannot train the decoder.
    old.critics[1].weight .*= -1
    continuous_bcq_update!(old,x,a,r,nx,done;samples=5,rng=MersenneTwister(943))
    @test agent.actor.weight != old.actor.weight
    @test agent.vae.encoder.weight != Float32[0.1 0.2;0.2 -0.3]
    @test agent.vae.decoder.weight != Float32[0.25 0.7]
    @test Flux.trainables(agent.vae) == Flux.trainables(old.vae)
    zero_gamma = continuous_bcq_fixture(;discount=0,phi=0,tau=1)
    before = copy(zero_gamma.actor.weight)
    res = continuous_bcq_update!(zero_gamma,x,a,r,fill(NaN32,1,3),falses(3);rng)
    @test res.targets == vec(r)
    @test zero_gamma.actor.weight == before
    @test Flux.trainables(zero_gamma.critics) == Flux.trainables(zero_gamma.target_critics)
end

@testset "Continuous BCQ validation before training" begin
    for bad in ((;phi=-1),(;phi=Inf),(;lambda=1.2),(;tau=0),(;discount=NaN),
                (;kl_weight=-1),(;actor_lr=0),(;vae_lr=false))
        @test_throws ArgumentError continuous_bcq_fixture(;bad...)
    end
    agent = continuous_bcq_fixture()
    vae = agent.vae
    @test_throws ArgumentError ContinuousBCQAgent(vae.encoder,vae.decoder,agent.actor,
                                                  agent.critics...;latent_dim=0)
    @test_throws ArgumentError ContinuousBCQAgent(vae.encoder,vae.decoder,vae.decoder,
                                                  agent.critics...;latent_dim=1)
    x = ones(Float32,1,2)
    saved = deepcopy(agent)
    @test_throws ArgumentError continuous_bcq_action(agent,x;samples=0)
    @test_throws ArgumentError continuous_bcq_action(agent,fill(NaN,1,1))
    @test_throws ArgumentError continuous_bcq_update!(agent,x,x,[1,2],x,trues(2);samples=true)
    @test_throws ArgumentError continuous_bcq_update!(agent,x,2x,[1,2],x,trues(2))
    @test_throws ArgumentError continuous_bcq_update!(agent,x,x,[1,2],fill(Inf,1,2),falses(2))
    @test_throws DimensionMismatch continuous_bcq_update!(agent,x,x,[1],x,trues(2))
    @test Flux.trainables(agent.vae) == Flux.trainables(saved.vae)
    @test Flux.trainables(agent.critics) == Flux.trainables(saved.critics)
    @test agent.actor.weight == saved.actor.weight
end
