# Continuous imitation uses normalized actions. Only SQIL needs successors.
function _imitation_pair(states, actions)
    states isa AbstractMatrix{<:Real} && !isempty(states) &&
        actions isa AbstractMatrix{<:Real} && !isempty(actions) &&
        size(states,2) == size(actions,2) ||
        throw(DimensionMismatch("expected nonempty state and action columns"))
    Base.require_one_based_indexing(states,actions)
    x = Matrix{Float32}(states)
    all(isfinite,x) || throw(ArgumentError("states must be finite in Float32"))
    all(a -> -1 <= a <= 1,actions) || throw(ArgumentError("actions must lie in [-1,1]"))
    return x,Matrix{Float32}(actions)
end

function _sqil_source(data)
    x,a = _imitation_pair(data.states,data.actions)
    next = data.next_states
    next isa AbstractMatrix{<:Real} && size(next) == size(x) ||
        throw(DimensionMismatch("next states must match current states"))
    Base.require_one_based_indexing(next)
    flags = _rollout_field(data.terminated,(size(x,2),),"terminated")
    return x,a,next,_episode_flags("terminated",flags)
end

"""
    continuous_sqil_batch(expert, replay)

Combine equal numbers of one-step transitions, expert first. Both inputs
provide states, actions, next_states (matrices, one sample per column)
and terminated (one flag per sample). Ignore any environment rewards.
The two copies of a shared transition retain their distinct labels.
Returns fields in the order accepted by `sac_update!`. Validation of
active successor values is deferred to SAC so padding can contain NaNs.
"""
function continuous_sqil_batch(expert,replay)
    x,a,nx,done = _sqil_source(expert)
    y,b,ny,ended = _sqil_source(replay)
    size(x) == size(y) && size(a) == size(b) ||
        throw(DimensionMismatch("SQIL needs matching features, actions and batch sizes"))
    n = size(x,2)
    return (;states=hcat(x,y),actions=hcat(a,b),rewards=vcat(ones(Float32,n),zeros(Float32,n)),
            next_states=hcat(nx,ny),terminated=vcat(done,ended))
end

"""
    continuous_sqil_update!(agent, expert, replay; rng=Random.default_rng())

Continuous SQIL with SAC as the soft control algorithm. Perform one
balanced imitation update on a SACAgent, using rewards 1 for demonstrations
and 0 for learner experience. Return SAC metrics and the assigned rewards.
"""
function continuous_sqil_update!(agent::SACAgent,expert,replay;rng::AbstractRNG=Random.default_rng())
    data = continuous_sqil_batch(expert,replay)
    stats = sac_update!(agent,data...;rng)
    return (;stats...,data.rewards)
end

function _gail_continuous_scores(discriminator, x, a)
    return Float64.(_critic_values(discriminator,x,a))
end

"""
    continuous_gail_rewards(discriminator, states, actions)

For one scalar expert logit per column of vcat(states,actions), return
-log(1-D) using a stable log-sigmoid, with D the expert probability.
"""
function continuous_gail_rewards(discriminator,states,actions)
    x,a = _imitation_pair(states,actions)
    return -logsigmoid.(-_gail_continuous_scores(discriminator,x,a))
end

"""
    continuous_gail_update!(model, discriminator, opt, discriminator_opt,
                            expert, rollout; discount=0.99, epochs=2,
                            entropy_coefficient=0, rng=Random.default_rng())

On-policy GAIL with a tanh Gaussian PPO learner. Use independent networks
`model=(actor=...,value=...)` as for continuous_ppo_sample and a scalar
discriminator. The expert supplies states and actions. The rollout supplies
states and pre_tanh (feature × sample matrices) and terminated. Collect
complete current-policy episodes in time order before every call, without
changing the model. Executed learner actions must equal tanh(pre_tanh).

Give the two classes equal weight, then recompute learner rewards using
the updated discriminator. Ignore environment rewards. Use Monte Carlo
returns minus frozen old values as advantages. Each PPO epoch uses the
entire rollout with the default clipping settings of continuous_ppo_update!.
"""
function continuous_gail_update!(model,discriminator,opt,discriminator_opt,expert,rollout;
                                 discount::Real=0.99,epochs::Integer=2,
                                 entropy_coefficient::Real=0,rng::AbstractRNG=Random.default_rng())
    _check_disjoint(model.actor,model.value,discriminator)
    gamma = _probability("discount",discount)
    passes = _positive_integer("epochs",epochs)
    !(entropy_coefficient isa Bool) && isfinite(Float64(entropy_coefficient)) &&
        entropy_coefficient >= 0 || throw(ArgumentError("invalid entropy coefficient"))
    xe,ae = _imitation_pair(expert.states,expert.actions)
    u = rollout.pre_tanh
    u isa AbstractMatrix{<:Real} && !isempty(u) ||
        throw(DimensionMismatch("expected a matrix of latent actions"))
    latent = Matrix{Float64}(u)
    all(isfinite,latent) || throw(ArgumentError("latent actions must be finite"))
    x,a = _imitation_pair(rollout.states,tanh.(latent))
    size(x,1) == size(xe,1) && size(a,1) == size(ae,1) ||
        throw(DimensionMismatch("expert and learner dimensions must agree"))
    n = size(x,2)
    flags = _rollout_field(rollout.terminated,(n,),"terminated")
    done = _episode_flags("terminated",flags)
    last(done) || throw(ArgumentError("GAIL requires complete episodes"))
    old = continuous_ppo_logprobs(model.actor(x),latent)
    values = _continuous_scalar_batch("values",model.value(x),n)
    discriminator_loss, grad = _rl_gradient(discriminator) do d
        pos = _gail_continuous_scores(d,xe,ae)
        neg = _gail_continuous_scores(d,x,a)
        -(mean(logsigmoid.(pos)) + mean(logsigmoid.(-neg))) / 2
    end
    Flux.update!(discriminator_opt,discriminator,grad)
    # No gradients pass through the discriminator into the actor or value.
    rewards = continuous_gail_rewards(discriminator,x,a)
    returns = discounted_returns(rewards;discount=gamma,terminated=done)
    ppo = continuous_ppo_update!(model,opt,x,latent,old,values,returns,returns .- values;
                                 epochs=passes,batch_size=n,entropy_coefficient,rng)
    return (;discriminator_loss,rewards,returns,ppo)
end
