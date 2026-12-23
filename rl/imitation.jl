# Discrete maximum-entropy Q-learning and imitation from demonstrations.
function _soft_q_targets(target, batch, discount, temperature)
    t = Float64(_positive_f32("temperature", temperature))
    config = DQNConfig(; discount, double_q=false)
    function soft_value(states)
        all(isfinite, states) || throw(ArgumentError("active next states must be finite"))
        q = Float64.(_bc_scores(target(states), "target Q values"))
        # Subtract the maximum before dividing by a potentially small temperature.
        m = maximum(q; dims=1)
        return m .+ t .* log.(sum(exp.((q .- m) ./ t); dims=1))
    end
    # A single output row reuses the terminal-aware n-step backup.
    return _transition_targets(batch, nothing, soft_value, config)
end

"""
    soft_q_targets(target, data; discount=0.99, temperature=1)

Soft Bellman targets on discrete actions. Add discount^n_steps times
temperature * logsumexp(Q_target(next) / temperature) to each accumulated
reward. Terminal and zero-discount successors never enter the target model.
"""
function soft_q_targets(target, data; discount=0.99, temperature=1)
    return _soft_q_targets(target, _transition_batch(data), discount, temperature)
end

"""
    soft_q_update!(online, target, opt, data; discount=0.99, temperature=1, tau=0.005)

One Flux step on half the mean squared soft TD error followed by a Polyak
target update. To sample the learned policy use softmax(Q / temperature)
along the action axis. Return the pre-update loss, rewards and TD targets.
"""
function soft_q_update!(online, target, opt, data; discount=0.99, temperature=1, tau=0.005)
    _check_disjoint(online, target)
    _offline_pair(online, target)
    batch, rate = _offline_batch(data, discount, tau)
    targets = _soft_q_targets(target, batch, discount, temperature)
    loss, grad = _rl_gradient(online) do model
        predicted = _offline_actions(model(batch.states), batch.actions)
        mean(abs2, Float64.(predicted) .- targets) / 2
    end
    Flux.update!(opt, online, grad)
    polyak_update!(target, online, rate)
    return (; loss, rewards=batch.rewards, targets)
end

function _imitation_samples(data)
    flat = _batch_vector(data)
    !isempty(flat) && all(t -> t isa Transition && t.n_steps == 1, flat) ||
        throw(ArgumentError("expected a nonempty batch of one-step transitions"))
    return flat
end

"""
    sqil_batch(expert, replay)

Combine two equal-sized one-step batches, labeling expert transitions 1
and learner transitions 0. Ignore environmental rewards. A transition
observed in both sources contributes both labels. Input records are unchanged.
"""
function sqil_batch(expert, replay)
    demos, samples = _imitation_samples(expert), _imitation_samples(replay)
    length(demos) == length(samples) || throw(DimensionMismatch("SQIL requires equally sized batches"))
    relabel(t, r) = Transition(t.state, t.action, r, t.next_state, t.terminated)
    return vcat(relabel.(demos, 1f0), relabel.(samples, 0f0))
end

"""Perform a balanced SQIL update. Keywords are those of [`soft_q_update!`](@ref)."""
function sqil_update!(online, target, opt, expert, replay; kwargs...)
    return soft_q_update!(online, target, opt, sqil_batch(expert, replay); kwargs...)
end

function _gail_data(data)
    batch = _transition_batch(_imitation_samples(data))
    all(isfinite, batch.states) || throw(ArgumentError("imitation states must be finite"))
    return batch
end

function _gail_scores(discriminator, batch, width=nothing)
    logits = _bc_scores(discriminator(batch.states), "discriminator logits")
    isnothing(width) || size(logits, 1) == width ||
        throw(DimensionMismatch("policy and discriminator action counts differ"))
    return Float64.(gather_actions(logits, batch.actions))
end

"""
    gail_rewards(discriminator, rollout)

The discriminator outputs one logit per action and state. Its sigmoid
D(s,a) is the expert probability. Return -log(1-D(s,a)) for logged actions,
using the logits directly even for saturated predictions.
"""
function gail_rewards(discriminator, rollout)
    scores = _gail_scores(discriminator, _gail_data(rollout))
    return -logsigmoid.(-scores)
end

"""
    gail_update!(policy, discriminator, policy_opt, discriminator_opt, expert, rollout;
                 discount=0.99, entropy_coefficient=0.01)

One alternating discrete GAIL update. Pass independent networks producing
action × batch logits, a batch of demonstrations and one or more complete
current-policy episodes in time order. Both inputs use one-step transitions.
Fit the discriminator with equal class weights, then recompute rewards and
take an entropy-regularized REINFORCE step on episode-aware returns. Ignore
environmental rewards. Collect new on-policy episodes before the next call.
"""
function gail_update!(policy, discriminator, policy_opt, discriminator_opt, expert, rollout;
                      discount=0.99, entropy_coefficient::Real=0.01)
    _check_disjoint(policy, discriminator)
    gamma = _probability("discount", discount)
    isfinite(entropy_coefficient) && entropy_coefficient >= 0 ||
        throw(ArgumentError("entropy_coefficient must be finite and nonnegative"))
    demos, samples = _gail_data(expert), _gail_data(rollout)
    last(samples.terminated) || throw(ArgumentError("GAIL needs complete on-policy episodes"))
    size(demos.states, 1) == size(samples.states, 1) ||
        throw(DimensionMismatch("expert and learner state dimensions differ"))
    logits = _bc_scores(policy(samples.states), "policy logits")
    size(logits, 2) == length(samples.actions) ||
        throw(DimensionMismatch("expected one policy output column per transition"))
    width = size(logits, 1)
    discriminator_loss, dg = _rl_gradient(discriminator) do model
        pos = _gail_scores(model, demos, width)
        neg = _gail_scores(model, samples, width)
        -(mean(logsigmoid.(pos)) + mean(logsigmoid.(-neg))) / 2
    end
    Flux.update!(discriminator_opt, discriminator, dg)
    # Reward generation is outside both gradient tapes.
    rewards = -logsigmoid.(-_gail_scores(discriminator, samples, width))
    returns = discounted_returns(rewards; discount=gamma, terminated=samples.terminated)
    policy_loss, pg = _rl_gradient(policy) do model
        reinforce_loss(model(samples.states), samples.actions, returns; entropy_coefficient)
    end
    Flux.update!(policy_opt, policy, pg)
    return (; discriminator_loss, policy_loss, rewards, returns)
end
