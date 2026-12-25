struct ContinuousBCQAgent{V,A,C,O}
    vae::V
    actor::A
    critics::C
    target_actor::A
    target_critics::C
    opt::O
    latent_dim::Int
    discount::Float32
    tau::Float32
    phi::Float32
    lambda::Float32
    kl_weight::Float32
end

"""
    ContinuousBCQAgent(encoder, decoder, actor, critic1, critic2; latent_dim,
                       discount=0.99, tau=0.005, phi=0.05, lambda=0.75,
                       kl_weight=0.5, vae_lr=1e-3, actor_lr=1e-3, critic_lr=1e-3)

Continuous batch-constrained Q-learning on normalized actions in [-1,1].
Use five independent columnwise networks. The encoder reads [state; action]
and outputs latent means followed by log standard deviations. The decoder
reads [state; latent]. The perturbation actor and both scalar critics read
[state; action]. Supply raw decoder and actor outputs. Both receive tanh
inside BCQ. The actor can change each coordinate by at most phi.
"""
function ContinuousBCQAgent(encoder,decoder,actor,critic1,critic2; latent_dim::Integer,
                             discount=0.99,tau=0.005,phi=0.05,lambda=0.75,
                             kl_weight=0.5,vae_lr=1e-3,actor_lr=1e-3,critic_lr=1e-3)
    _check_disjoint(encoder,decoder,actor,critic1,critic2)
    d = _positive_integer("latent_dim",latent_dim)
    d <= typemax(Int) ÷ 2 || throw(ArgumentError("too many latent dimensions"))
    rate = _positive_f32("tau",tau)
    tau <= 1 || throw(ArgumentError("tau must be in (0,1]"))
    for (name,value) in (("discount",discount),("phi",phi),("lambda",lambda))
        value isa Bool && throw(ArgumentError("$name must be a probability"))
        _probability(name,value)
    end
    vae = (;encoder,decoder)
    critics = (critic1,critic2)
    setup(model,lr) = Flux.setup(Flux.Adam(_positive_f32("learning rate",lr)),model)
    opt = (vae=setup(vae,vae_lr),actor=setup(actor,actor_lr),critics=setup(critics,critic_lr))
    return ContinuousBCQAgent(vae,actor,critics,deepcopy(actor),deepcopy(critics),opt,
                              d,Float32(discount),rate,Float32(phi),Float32(lambda),
                              _td3_noise("kl_weight",kl_weight))
end

"""
    continuous_bcq_vae_loss(vae, states, actions, noise; kl_weight=0.5)

Use agent.vae or (encoder=..., decoder=...). Supply standard normal noise
of shape latent_dim × batch. Minimize mean squared reconstruction error
plus kl_weight times the mean KL to a unit Gaussian per latent coordinate.
The posterior sample is reparameterized and is not clipped.
"""
function continuous_bcq_vae_loss(vae,states,actions,noise;kl_weight=0.5)
    weight = _td3_noise("kl_weight",kl_weight)
    _bc_scores(states,"states")
    _bc_scores(actions,"actions")
    _bc_scores(noise,"latent noise")
    d,n = size(noise)
    size(states,2) == size(actions,2) == n || throw(DimensionMismatch("batch widths differ"))
    all(x -> -1 <= x <= 1,actions) || throw(ArgumentError("actions must lie in [-1,1]"))
    params = _bc_scores(vae.encoder(vcat(states,actions)),"posterior parameters")
    size(params) == (2d,n) || throw(DimensionMismatch("expected latent means and log scales"))
    mu = params[1:d,:]
    log_std = clamp.(params[d+1:end,:],-4f0,15f0)
    z = mu .+ exp.(log_std) .* noise
    all(isfinite,z) || throw(ArgumentError("non-finite posterior sample"))
    predicted = _td3_policy(vae.decoder,vcat(states,z),size(actions,1))
    reconstruction_loss = mean(abs2,Float64.(predicted) .- actions)
    log_var = 2 .* Float64.(log_std)
    kl_loss = 0.5 * mean(abs2.(Float64.(mu)) .+ (expm1.(log_var) .- log_var))
    return (;loss=reconstruction_loss + weight * kl_loss,reconstruction_loss,kl_loss)
end

function _bcq_decode(agent,x,width,rng)
    # BCQ clips draws from the prior, not the posterior used for training.
    z = clamp.(randn(rng,Float32,agent.latent_dim,size(x,2)),-0.5f0,0.5f0)
    return _td3_policy(agent.vae.decoder,vcat(x,z),width)
end

function _bcq_perturb(actor,x,base,phi)
    shift = _td3_policy(actor,vcat(x,base),size(base,1))
    return clamp.(base .+ phi .* shift,-1f0,1f0)
end

function _bcq_candidates(agent,x,k,target,rng,width=nothing)
    n = size(x,2)
    k <= typemax(Int) ÷ n ÷ max(size(x,1),agent.latent_dim) ||
        throw(ArgumentError("too many candidates"))
    # Consecutive blocks of k columns belong to a single state.
    repeated = repeat(x;inner=(1,k))
    base = _bcq_decode(agent,repeated,width,rng)
    actor = target ? agent.target_actor : agent.actor
    actions = _bcq_perturb(actor,repeated,base,agent.phi)
    critics = target ? agent.target_critics : agent.critics
    q1 = _critic_values(critics[1],repeated,actions)
    scores = if target
        q2 = _critic_values(critics[2],repeated,actions)
        w = Float64(agent.lambda)
        w .* min.(q1,q2) .+ (1-w) .* max.(q1,q2)
    else
        q1
    end
    scores = reshape(scores,k,n)
    indices = map(argmax,eachcol(scores))
    selected = actions[:,indices .+ (0:n-1).*k]
    return (;base=reshape(base,:,k,n),actions=reshape(actions,:,k,n),scores,indices,selected)
end

"""
    continuous_bcq_candidates(agent, states; samples=100, target=false, rng=...)

Draw actions from the current conditional decoder and perturb them.
Return base and actions as action × samples × batch tensors, scores as
samples × batch, the first maximizing index per state, and selected actions.
Use online Q1 at execution. With target=true use the target actor and
lambda * min(Q1,Q2) + (1-lambda) * max(Q1,Q2) from the target critics.
"""
function continuous_bcq_candidates(agent::ContinuousBCQAgent,states;samples::Integer=100,
                                   target::Bool=false,rng::AbstractRNG=Random.default_rng())
    k = _positive_integer("samples",samples)
    _bc_scores(states,"states")
    x = Matrix{Float32}(states)
    all(isfinite,x) || throw(ArgumentError("states must be finite in Float32"))
    return _bcq_candidates(agent,x,k,target,rng)
end

"""Select the highest online Q1 candidate for each state. Evaluation uses sampling."""
function continuous_bcq_action(agent::ContinuousBCQAgent,states;samples::Integer=100,
                               rng::AbstractRNG=Random.default_rng())
    return continuous_bcq_candidates(agent,states;samples,rng).selected
end

"""
    continuous_bcq_update!(agent, states, actions, rewards, next_states, terminated;
                           samples=10, rng=Random.default_rng())

One synchronous BCQ step from a single pre-update snapshot. Bootstrap with
the largest mixed target score over sampled successors. Terminal or zero
discount successors are never evaluated. Train the VAE on logged actions,
both critics on fixed one-step targets, and the perturbation actor against
online Q1 using fresh, detached decoder samples. Polyak-average the actor
and critics into their targets. Return pre-update losses and TD targets.
"""
function continuous_bcq_update!(agent::ContinuousBCQAgent,states,actions,rewards,next_states,
                                terminated;samples::Integer=10,rng::AbstractRNG=Random.default_rng())
    k = _positive_integer("samples",samples)
    batch = _continuous_batch(states,actions,rewards,next_states,terminated,agent.discount)
    x,a = batch.states,batch.actions
    d,n = size(a)
    targets = copy(batch.rewards)
    if !isempty(batch.active)
        draws = _bcq_candidates(agent,batch.next_states,k,true,rng,d)
        best = vec(maximum(draws.scores;dims=1))
        targets[batch.active] .+= Float64(agent.discount) .* best
        all(isfinite,targets) || throw(ArgumentError("TD targets must be finite in Float32"))
    end

    noise = randn(rng,Float32,agent.latent_dim,n)
    vae, gv = _rl_gradient(agent.vae) do model
        continuous_bcq_vae_loss(model,x,a,noise;kl_weight=agent.kl_weight)
    end
    (_,critic1_loss,critic2_loss), gc = _rl_gradient(agent.critics) do critics
        l1 = mean(abs2,Float64.(_critic_values(critics[1],x,a)) .- targets)
        l2 = mean(abs2,Float64.(_critic_values(critics[2],x,a)) .- targets)
        (l1+l2,l1,l2)
    end
    base = _bcq_decode(agent,x,d,rng)
    actor_loss, ga = _rl_gradient(agent.actor) do actor
        perturbed = _bcq_perturb(actor,x,base,agent.phi)
        -mean(Float64.(_critic_values(agent.critics[1],x,perturbed)))
    end
    Flux.update!(agent.opt.vae,agent.vae,gv)
    Flux.update!(agent.opt.critics,agent.critics,gc)
    Flux.update!(agent.opt.actor,agent.actor,ga)
    polyak_update!(agent.target_actor,agent.actor,agent.tau)
    polyak_update!(agent.target_critics,agent.critics,agent.tau)
    return (;vae_loss=vae.loss,reconstruction_loss=vae.reconstruction_loss,kl_loss=vae.kl_loss,
            critic1_loss,critic2_loss,actor_loss,targets)
end
