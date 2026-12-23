const _OFFLINE_ACTION_LIMIT = Float64(prevfloat(1f0))

"""
    continuous_offline_logprobs(parameters, actions)

Joint log density of each logged action under the tanh Gaussian policy.
Rows of parameters are means followed by log standard deviations, with the
same [-20, 2] log-scale clamp as SAC. Normalize actions to [-1, 1] before
calling. For the inverse tanh only, bound their magnitude by prevfloat(1f0).
A boundary log density is thus evaluated just inside the open support.
"""
function continuous_offline_logprobs(parameters, actions)
    actions isa AbstractMatrix{<:Real} && !isempty(actions) ||
        throw(DimensionMismatch("expected a nonempty action × sample matrix"))
    all(a -> -1 <= a <= 1, actions) || throw(ArgumentError("actions must lie in [-1,1]"))
    limit = _OFFLINE_ACTION_LIMIT
    latent = atanh.(clamp.(Float64.(actions), -limit, limit))
    return continuous_ppo_logprobs(parameters, latent)
end

"""
    continuous_offline_action(models, states; deterministic=true, rng=Random.default_rng())

Return tanh of the latent means, or sample one normalized action per column
with deterministic=false. Only the actor is evaluated.
"""
function continuous_offline_action(models, states; deterministic::Bool=true,
                                   rng::AbstractRNG=Random.default_rng())
    states isa AbstractMatrix{<:Real} && !isempty(states) ||
        throw(DimensionMismatch("expected a nonempty feature × sample matrix"))
    x = Matrix{Float32}(states)
    all(isfinite, x) || throw(ArgumentError("states must be finite in Float32"))
    mu, log_std = _sac_parts(models.actor(x), size(x,2))
    deterministic && return tanh.(mu)
    return tanh.(mu .+ exp.(log_std) .* randn(rng, Float32, size(mu)))
end

function _continuous_scalar_batch(label, x, n)
    return Float64.(_policy_batch(label, _rollout_field(x, (n,), label), n))
end

function _continuous_regression(q1, q2, parameters, actions, targets, log_weights, max_weight)
    cap = _positive_f32("max_weight", max_weight)
    weights = exp.(min.(Flux.Zygote.dropgrad(log_weights), log(Float64(cap))))
    logp = continuous_offline_logprobs(parameters, Flux.Zygote.dropgrad(actions))
    actor_loss = -mean(weights .* logp)
    y = _continuous_scalar_batch("TD targets", Flux.Zygote.dropgrad(targets), length(logp))
    q_loss = (mean(abs2, q1 .- y) + mean(abs2, q2 .- y)) / 2
    return q_loss, actor_loss
end

"""
    continuous_iql_loss(q1, q2, values, parameters, actions, td_targets, target_q;
                        expectile=0.7, beta=3, max_weight=100)

Twin critics predict logged Q values. Regress V to the expectile of the
lower target Q. Fit the actor by maximum likelihood on the same actions,
with detached weights min(exp(beta * (target_q - V)), max_weight).
Use beta=0 and max_weight >= 1 for unweighted behavior cloning.
"""
function continuous_iql_loss(q1, q2, values, parameters, actions, td_targets, target_q;
                             expectile::Real=0.7, beta::Real=3, max_weight::Real=100)
    !(beta isa Bool) && beta >= 0 && isfinite(Float64(beta)) ||
        throw(ArgumentError("beta must be finite and nonnegative"))
    n = size(actions, 2)
    a = _continuous_scalar_batch("q1", q1, n)
    b = _continuous_scalar_batch("q2", q2, n)
    v = _continuous_scalar_batch("values", values, n)
    lower = _continuous_scalar_batch("target Q", Flux.Zygote.dropgrad(target_q), n)
    advantage = lower .- v
    value_loss = expectile_loss(advantage; expectile)
    q_loss, actor_loss = _continuous_regression(a, b, parameters, actions, td_targets,
                                                Float64(beta) .* advantage, max_weight)
    return (; loss=q_loss + actor_loss + value_loss, q_loss, actor_loss, value_loss)
end

"""
    continuous_awac_loss(q1, q2, parameters, actions, td_targets, baseline;
                         lambda=1, max_weight=100)

Use the lower online critic on logged actions minus a policy estimate of
V as advantage. Fit a tanh Gaussian by weighted maximum likelihood with
detached weights min(exp(advantage/lambda), max_weight). Both critics use
only the fixed TD targets. Weights are not normalized across samples.
"""
function continuous_awac_loss(q1, q2, parameters, actions, td_targets, baseline;
                              lambda::Real=1, max_weight::Real=100)
    temperature = _positive_f32("lambda", lambda)
    n = size(actions, 2)
    a = _continuous_scalar_batch("q1", q1, n)
    b = _continuous_scalar_batch("q2", q2, n)
    v = _continuous_scalar_batch("baseline", Flux.Zygote.dropgrad(baseline), n)
    advantage = min.(a, b) .- v
    q_loss, actor_loss = _continuous_regression(a, b, parameters, actions, td_targets,
                                                advantage ./ temperature, max_weight)
    return (; loss=q_loss + actor_loss, q_loss, actor_loss)
end

function _continuous_offline_batch(models, target, states, actions, rewards,
                                    next_states, terminated, discount, tau)
    _check_disjoint(values(models)..., target.q1, target.q2)
    _offline_pair((;models.q1, models.q2), target)
    gamma = _probability("discount", discount)
    rate = _positive_f32("tau", tau)
    tau <= 1 || throw(ArgumentError("tau must be in (0, 1]"))
    batch = _continuous_batch(states, actions, rewards, next_states, terminated, gamma)
    return batch, gamma, rate
end

function _continuous_lower(critics, states, actions)
    return min.(_critic_values(critics.q1, states, actions),
                _critic_values(critics.q2, states, actions))
end

function _continuous_backup(f, batch, gamma)
    targets = copy(batch.rewards)
    if !isempty(batch.active)
        v = f(batch.next_states)
        targets[batch.active] .+= Float64(gamma) .* vec(v)
        all(isfinite, targets) || throw(ArgumentError("TD targets must be finite in Float32"))
    end
    return targets
end

function _continuous_fit!(loss, models, target, opt, batch, rate)
    x, a = batch.states, batch.actions
    stats, grad = _rl_gradient(models) do m
        q1 = _critic_values(m.q1, x, a)
        q2 = _critic_values(m.q2, x, a)
        loss(m, q1, q2, m.actor(x))
    end
    Flux.update!(opt, models, grad)
    polyak_update!(target, (;models.q1, models.q2), rate)
    return stats
end

"""
    continuous_iql_update!(models, target, opt, states, actions, rewards, next_states,
                           terminated; discount=0.99, tau=0.005, expectile=0.7,
                           beta=3, max_weight=100)

One-step continuous IQL. Set up independent networks in the named tuple
models=(q1=..., q2=..., value=..., actor=...), target=deepcopy((;models.q1,
models.q2)) and opt=Flux.setup(optimizer, models). Critics read vcat(s,a).
Bootstrap with V(next_state) without sampling any actions. Omit terminal
successors. Update all networks from one pre-step snapshot and Polyak-average
both target critics. Return pre-step losses, TD targets and clipped target Q.
"""
function continuous_iql_update!(models, target, opt, states, actions, rewards, next_states,
                                terminated; discount::Real=0.99, tau::Real=0.005,
                                expectile::Real=0.7, beta::Real=3, max_weight::Real=100)
    batch, gamma, rate = _continuous_offline_batch(models, target, states, actions,
                                                   rewards, next_states, terminated, discount, tau)
    target_q = _continuous_lower(target, batch.states, batch.actions)
    targets = _continuous_backup(batch, gamma) do x
        _offline_value(models.value, x)
    end
    stats = _continuous_fit!(models, target, opt, batch, rate) do m, q1, q2, params
        v = _offline_value(m.value, batch.states)
        continuous_iql_loss(q1, q2, v, params, batch.actions, targets, target_q;
                            expectile, beta, max_weight)
    end
    return (; stats..., targets, target_q)
end

# Each block of columns corresponds to one independent policy draw across
# the whole batch. Take the minimum per action before averaging over draws.
function _continuous_policy_value(critics, actor, states, action_dim, samples, rng)
    n = size(states, 2)
    params = actor(states)
    mu, log_std = _sac_parts(params, n)
    size(mu,1) == action_dim || throw(DimensionMismatch("actor and log action counts differ"))
    noise = randn(rng, Float32, action_dim, n, samples)
    actions = tanh.(mu .+ exp.(log_std) .* noise)
    lower = _continuous_lower(critics, repeat(states, 1, samples),
                              reshape(actions, action_dim, :))
    return vec(mean(reshape(Float64.(lower), n, samples); dims=2))
end

"""
    continuous_awac_update!(models, target, opt, states, actions, rewards, next_states,
                            terminated; discount=0.99, tau=0.005, lambda=1, max_weight=100,
                            samples=1, rng=Random.default_rng())

As in continuous IQL, omitting the value network from models. Use independent
draws from the current policy for each nonterminal successor (target critics)
and each current state (online critics). Average the lower Q over samples
without an entropy bonus. Return pre-step losses, TD targets and baselines.
"""
function continuous_awac_update!(models, target, opt, states, actions, rewards, next_states,
                                 terminated; discount::Real=0.99, tau::Real=0.005,
                                 lambda::Real=1, max_weight::Real=100, samples::Integer=1,
                                 rng::AbstractRNG=Random.default_rng())
    draws = _positive_integer("samples", samples)
    # Reject invalid weights before consuming the caller's random stream.
    _positive_f32("lambda", lambda)
    _positive_f32("max_weight", max_weight)
    batch, gamma, rate = _continuous_offline_batch(models, target, states, actions,
                                                   rewards, next_states, terminated, discount, tau)
    value(critics, x) = _continuous_policy_value(critics, models.actor, x,
                                                size(batch.actions,1), draws, rng)
    targets = _continuous_backup(x -> value(target, x), batch, gamma)
    baseline = value(models, batch.states)
    stats = _continuous_fit!(models, target, opt, batch, rate) do m, q1, q2, params
        continuous_awac_loss(q1, q2, params, batch.actions, targets, baseline; lambda, max_weight)
    end
    return (; stats..., targets, baseline)
end
