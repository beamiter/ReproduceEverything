# Soft actor-critic for continuous actions normalized to [-1, 1].
struct SACAgent{A,C,OA,OC,T}
    actor::A
    critics::C
    target_critics::C
    actor_opt::OA
    critic_opt::OC
    temperature::T
    discount::Float32
    tau::Float32
end

"""
    SACAgent(actor, critic1, critic2; discount=0.99, tau=0.005, alpha=0.2,
             automatic_entropy=false, target_entropy=nothing,
             actor_lr=3e-4, critic_lr=3e-4, alpha_lr=3e-4)

Set up independent Adam states and target critics. The actor emits a matrix
with means followed by log standard deviations along the feature axis.
Each critic predicts one Q value per column of `vcat(states, actions)`.
Use deterministic forward passes, with policy randomness supplied to
[`sac_action`](@ref) and [`sac_update!`](@ref) through `rng`.

With automatic entropy tuning, optimize log temperature against the
specified differential entropy target (default `-size(actions,1)`).
Otherwise the positive temperature stays fixed at `alpha`.
"""
function SACAgent(actor,critic1,critic2; discount::Real=0.99f0,tau::Real=0.005f0,
                  alpha::Real=0.2f0,automatic_entropy::Bool=false,target_entropy=nothing,
                  actor_lr::Real=3f-4,critic_lr::Real=3f-4,alpha_lr::Real=3f-4)
    _check_disjoint(actor,critic1,critic2)
    gamma = _probability("discount",discount)
    mix = _positive_f32("tau",tau)
    tau <= 1 || throw(ArgumentError("tau must be in (0, 1]"))
    a = _positive_f32("alpha",alpha)
    policy_rate = _positive_f32("actor_lr",actor_lr)
    value_rate = _positive_f32("critic_lr",critic_lr)
    temp_rate = _positive_f32("alpha_lr",alpha_lr)
    if !isnothing(target_entropy)
        automatic_entropy || throw(ArgumentError("target_entropy requires automatic_entropy=true"))
        target_entropy isa Real && !(target_entropy isa Bool) ||
            throw(ArgumentError("target_entropy must be a real number"))
        target_entropy = _finite_float32("target_entropy",target_entropy)
    end
    temperature = if automatic_entropy
        log_alpha = [min(log(a),prevfloat(log(floatmax(Float32))))]
        (;log_alpha,target_entropy,optimizer=Flux.setup(Flux.Adam(temp_rate),log_alpha))
    else
        a
    end
    critics = (critic1,critic2)
    actor_opt = Flux.setup(Flux.Adam(policy_rate),actor)
    critic_opt = Flux.setup(Flux.Adam(value_rate),critics)
    return SACAgent(actor,critics,deepcopy(critics),actor_opt,critic_opt,temperature,gamma,mix)
end

"""Current positive SAC entropy coefficient."""
function sac_temperature(agent::SACAgent)
    temp = agent.temperature
    return temp isa Real ? temp : exp(only(temp.log_alpha))
end

function _sac_parts(parameters,batch)
    parameters isa AbstractMatrix{<:Real} && size(parameters,2)==batch &&
        !isempty(parameters) && iseven(size(parameters,1)) ||
        throw(DimensionMismatch("actor must output [2 * action_dim, batch]"))
    all(isfinite,parameters) || throw(ArgumentError("actor parameters must be finite"))
    d = size(parameters,1) ÷ 2
    return parameters[1:d,:], clamp.(parameters[d+1:end,:],-20f0,2f0)
end

"""
    sac_sample(parameters, noise) -> (actions, logprobs)

Reparameterize a diagonal Gaussian with explicit standard normal `noise`
of shape `[action_dim, batch]`. Clamp log standard deviations to [-20, 2],
then apply tanh. Return one Jacobian-corrected joint log density per sample.
"""
function sac_sample(parameters,noise::AbstractMatrix{<:Real})
    mu,log_std = _sac_parts(parameters,size(noise,2))
    size(noise)==size(mu) || throw(DimensionMismatch("noise must match the action means"))
    all(isfinite,noise) || throw(ArgumentError("Gaussian noise must be finite"))
    u = mu .+ exp.(log_std) .* noise
    T = eltype(u)
    # Evaluate log(1-tanh(u)^2) before squashing, even when tanh rounds to ±1.
    log_jacobian = 2 .* (T(log(2)) .- u .+ logsigmoid.(2 .* u))
    gaussian = -log_std .- (abs2.(T.(noise)) .+ T(log(2π))) ./ 2
    logprobs = vec(sum(gaussian .- log_jacobian;dims=1))
    all(isfinite,logprobs) || throw(ArgumentError("non-finite SAC log density"))
    return (;actions=tanh.(u),logprobs)
end

"""Draw one normalized action per state, or return tanh of the means without consuming RNG."""
function sac_action(agent::SACAgent,states;deterministic::Bool=false,
                    rng::AbstractRNG=Random.default_rng())
    states isa AbstractMatrix{<:Real} && !isempty(states) ||
        throw(DimensionMismatch("states must have nonempty [features, batch] shape"))
    x = Float32.(states)
    all(isfinite,x) || throw(ArgumentError("states must be finite in Float32"))
    mu,log_std = _sac_parts(agent.actor(x),size(x,2))
    deterministic && return tanh.(mu)
    return tanh.(mu .+ exp.(log_std) .* randn(rng,Float32,size(mu)))
end

"""
    sac_targets(rewards, terminated, q1, q2, logprobs; discount=0.99, alpha=0.2)

Compute detached one-step targets `r + discount * (min(q1,q2) - alpha * logπ)`.
Only nonterminal transitions with positive discount read bootstrap values.
Each input may be a vector, a row or a column of batch scalars.
"""
function sac_targets(rewards,terminated,q1,q2,logprobs;discount::Real=0.99f0,alpha::Real=0.2f0)
    gamma = _probability("discount",discount)
    a = _positive_f32("alpha",alpha)
    n = length(rewards)
    n>0 || throw(ArgumentError("SAC targets require at least one transition"))
    batch(x,name) = _rollout_field(x,(n,),name)
    r = batch(rewards,"rewards")
    done = _episode_flags("terminated",batch(terminated,"terminated"))
    first_q,second_q = batch(q1,"q1"),batch(q2,"q2")
    lp = batch(logprobs,"logprobs")
    return map(1:n) do i
        reward = _finite_float32("rewards",r[i])
        (done[i] || iszero(gamma)) && return reward
        q = min(_finite_float32("q1",first_q[i]),_finite_float32("q2",second_q[i]))
        logp = _finite_float32("logprobs",lp[i])
        value = q - a * logp
        # The entropy-adjusted Q can exceed Float32 even when the
        # discounted target fits. Keep normal batches in Float32.
        target = isfinite(value) ? reward + gamma * value :
                 reward + gamma * (q - Float64(a) * logp)
        _finite_float32("SAC target",target)
    end
end

function _sac_bootstrap(agent,data,alpha,rng)
    targets = copy(data.rewards)
    active = data.active
    isempty(active) && return targets
    x = data.next_states
    noise = randn(rng,Float32,size(data.actions,1),length(active))
    sample = sac_sample(agent.actor(x),noise)
    q1 = _critic_values(agent.target_critics[1],x,sample.actions)
    q2 = _critic_values(agent.target_critics[2],x,sample.actions)
    targets[active] = sac_targets(data.rewards[active],data.terminated[active],q1,q2,
                                  sample.logprobs;discount=agent.discount,alpha)
    return targets
end

"""
    sac_update!(agent, states, actions, rewards, next_states, terminated; rng=Random.default_rng())

Perform one minibatch SAC update. Matrices have features in rows, samples in
columns. Compute both critic MSE gradients and the reparameterized actor
gradient from the same pre-update networks. Then step Adam and blend the
updated critics into their targets. Losses and sampled entropy are from the
forward passes, `alpha` is the temperature for the next update.
"""
function sac_update!(agent::SACAgent,states,actions,rewards,next_states,terminated;
                     rng::AbstractRNG=Random.default_rng())
    data = _continuous_batch(states,actions,rewards,next_states,terminated,agent.discount)
    x,a = data.states,data.actions
    alpha = sac_temperature(agent)
    targets = _sac_bootstrap(agent,data,alpha,rng)
    (_,critic1_loss,critic2_loss),gc = _rl_gradient(agent.critics) do critics
        loss1 = mean(abs2,_critic_values(critics[1],x,a) .- targets)
        loss2 = mean(abs2,_critic_values(critics[2],x,a) .- targets)
        (loss1 + loss2,loss1,loss2)
    end
    return _sac_finish!(agent,x,a,alpha,targets,gc,critic1_loss,critic2_loss,rng)
end

# SAC and continuous CQL differ in the critic objective. The policy,
# temperature and target steps share the same pre-update snapshot.
function _sac_finish!(agent,x,a,alpha,targets,gc,critic1_loss,critic2_loss,rng)
    noise = randn(rng,Float32,size(a))
    critic1,critic2 = agent.critics
    (actor_loss,entropy),ga = _rl_gradient(agent.actor) do actor
        sample = sac_sample(actor(x),noise)
        q1 = _critic_values(critic1,x,sample.actions)
        q2 = _critic_values(critic2,x,sample.actions)
        mean(alpha .* sample.logprobs .- min.(q1,q2)), -mean(sample.logprobs)
    end

    temp = agent.temperature
    if !(temp isa Real)
        target = something(temp.target_entropy,-size(a,1))
        # d/d(log α) of -log α * E[log π + target], with policy detached.
        gradient = _finite_float32("temperature gradient",entropy-target)
        Flux.update!(temp.optimizer,temp.log_alpha,[gradient])
        clamp!(temp.log_alpha,log(nextfloat(0f0)),prevfloat(log(floatmax(Float32))))
    end
    Flux.update!(agent.critic_opt,agent.critics,gc)
    Flux.update!(agent.actor_opt,agent.actor,ga)
    polyak_update!(agent.target_critics,agent.critics,agent.tau)
    return (;actor_loss,critic1_loss,critic2_loss,entropy,alpha=sac_temperature(agent),targets)
end
