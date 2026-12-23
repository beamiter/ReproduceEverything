# Rainbow uses the same atom × action × sample gather as quantile DQN.
function _rainbow_logits(model, inputs, atoms)
    logits = model(inputs)
    logits isa AbstractArray{<:Real,3} && size(logits, 1) == atoms && size(logits, 2) > 0 &&
        size(logits, 3) == size(inputs, 2) ||
        throw(DimensionMismatch("expected Rainbow logits of shape (atoms, actions, batch)"))
    all(isfinite, logits) || throw(ArgumentError("Rainbow logits must be finite"))
    return logits
end

function _rainbow_targets(online, target, batch, support, discount)
    gamma = _probability("discount", discount)
    atoms = length(support)
    chosen = zeros(Float64, atoms, length(batch.actions))
    active = iszero(gamma) ? Int[] : findall(!, batch.terminated)
    if !isempty(active)
        inputs = stack(_state_vector(batch.transitions[i].next_state) for i in active)
        size(inputs, 1) == size(batch.states, 1) ||
            throw(DimensionMismatch("current and next feature counts must match"))
        all(isfinite, inputs) || throw(ArgumentError("active next states must be finite"))
        scores = _rainbow_logits(online, inputs, atoms)
        frozen = _rainbow_logits(target, inputs, atoms)
        size(scores) == size(frozen) || throw(DimensionMismatch("online and target action counts differ"))
        # Double DQN chooses one action using the online expectation. Evaluate
        # that same action's entire categorical distribution on the target.
        means = c51_expected_values(softmax(Float64.(scores); dims=1), support)
        selected = _quantile_actions(frozen, map(argmax, eachcol(means)))
        chosen[:, active] .= softmax(Float64.(selected); dims=1)
    end
    return c51_projection(chosen, batch.rewards, batch.terminated, support;
                          discount=gamma, n_steps=batch.n_steps)
end

"""
    rainbow_targets(online, target, transitions, support; discount=0.99)

Return projected C51 distributions (atoms × batch) using the current noise
realizations. Each transition contains the discounted reward accumulated
over its n_steps. Terminal or zero-discount successors are never evaluated.
"""
function rainbow_targets(online, target, transitions, support; discount::Real=0.99)
    return _rainbow_targets(online, target, _transition_batch(transitions), support, discount)
end

"""
    rainbow_update!(online, target, opt, transitions, support;
                    discount=0.99, weights=nothing, rng=Random.default_rng())

Resample both noisy networks once. The online network keeps the same noise
for action selection and the gradient. Return the weighted mean categorical
cross-entropy and unweighted per-sample KL(projected target || prediction)
priorities from that same pre-update pass. Synchronize the target separately.
"""
function rainbow_update!(online, target, opt, transitions, support;
                         discount::Real=0.99, weights=nothing, rng::AbstractRNG=Random.default_rng())
    _check_disjoint(online, target)
    batch = _transition_batch(transitions)
    all(isfinite, batch.states) || throw(ArgumentError("states must be finite"))
    normalized = _quantile_weights(weights, length(batch.actions))
    reset_noise!(online; rng)
    reset_noise!(target; rng)
    projected = _rainbow_targets(online, target, batch, support, discount)
    # Flux differentiates the first return value only. Retain logp to
    # compute replay priorities without a second pass or a fresh noise draw.
    (loss, logp), grads = Flux.withgradient(online) do model
        logits = _rainbow_logits(model, batch.states, length(support))
        selected = _quantile_actions(logits, batch.actions)
        lp = logsoftmax(Float64.(selected); dims=1)
        ce = vec(-sum(_masked_log_product(projected, lp); dims=1))
        return _nonnegative_mean(ce, normalized), lp
    end
    isfinite(loss) || throw(ErrorException("non-finite Rainbow loss"))
    all(g -> all(isfinite, g), Flux.trainables(grads[1])) ||
        throw(ErrorException("non-finite Rainbow gradient"))
    kl = vec(sum(_masked_log_product(projected, log.(projected) .- logp); dims=1))
    all(isfinite, kl) || throw(ErrorException("non-finite Rainbow priorities"))
    priorities = max.(0.0, kl)  # A matching distribution can round just below zero.
    Flux.update!(opt, online, grads[1])
    return (; loss, priorities)
end

"""
    rainbow_replay_update!(online, target, opt, buffer, batch_size, support;
                           discount=0.99, beta=0.4, rng=Random.default_rng())

Draw from a prefilled prioritized replay buffer using its own RNG. Apply
importance weights, then write unweighted KL priorities back to the sampled
physical slots. The replay buffer adds its epsilon exactly once.
"""
function rainbow_replay_update!(online, target, opt, buffer::Union{IndexedReplayBuffer,PrioritizedReplayBuffer},
                                batch_size::Integer, support; discount::Real=0.99, beta::Real=0.4,
                                rng::AbstractRNG=Random.default_rng())
    samples, slots, weights = sample_batch(buffer, batch_size; beta)
    result = rainbow_update!(online, target, opt, samples, support; discount, weights, rng)
    update_priorities!(buffer, slots, result.priorities)
    return (; result..., slots, weights)
end
