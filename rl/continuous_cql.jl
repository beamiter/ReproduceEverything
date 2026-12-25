# Continuous CQL(H) with an importance-sampled log partition function.
function _cql_temperature(temperature)
    t = Float64(temperature)
    !(temperature isa Bool) && isfinite(t) && t > 0 ||
        throw(ArgumentError("temperature must be finite and positive"))
    return t
end

"""
    continuous_cql_penalty(logged_q, sampled_q, log_densities; temperature=1)

Mean over states of T log(mean(exp(Q_i/T - log ρ_i))) - Q_logged.
Columns of sampled_q and log_densities are states, rows are proposals.
Use joint log densities with respect to Lebesgue measure on the normalized
action box. The density correction is outside the division by T. Only the
two sets of Q values receive gradients. A constant Q and uniform proposals
give T * action_dim * log(2), with zero gradient for a shared constant.
"""
function continuous_cql_penalty(logged_q, sampled_q, log_densities; temperature::Real=1)
    t = _cql_temperature(temperature)
    sampled_q isa AbstractMatrix{<:Real} && !isempty(sampled_q) &&
        log_densities isa AbstractMatrix{<:Real} && size(log_densities) == size(sampled_q) ||
        throw(DimensionMismatch("expected matching nonempty proposal × batch matrices"))
    all(isfinite, sampled_q) && all(isfinite, log_densities) ||
        throw(ArgumentError("proposal values and log densities must be finite"))
    recorded = _continuous_scalar_batch("logged Q", logged_q, size(sampled_q,2))
    q = Float64.(sampled_q)
    log_rho = Float64.(Flux.Zygote.dropgrad(log_densities))
    # Shift before division to preserve small gaps on a large value offset,
    # then shift again after density correction to stabilize log-mean-exp.
    peak = Flux.Zygote.dropgrad(maximum(q; dims=1))
    z = _scaled_gap.(q,peak,t) .- log_rho
    top = Flux.Zygote.dropgrad(maximum(z; dims=1))
    log_mean = top .+ log.(mean(exp.(z .- top); dims=1))
    return mean((vec(peak) .- recorded) .+ t .* vec(log_mean))
end

function _cql_proposals(actor, states, d, k, rng)
    b = size(states,2)
    k <= typemax(Int) ÷ 2 ÷ b ÷ max(size(states,1), 2d) ||
        throw(ArgumentError("too many CQL samples"))
    # Group draws by state. Evaluate the policy once per original column.
    params = repeat(actor(states); inner=(1,k))
    uniform = 2f0 .* rand(rng, Float32, d, k*b) .- 1f0
    policy = sac_sample(params, randn(rng, Float32, d, k*b))
    actions = cat(reshape(uniform,d,k,b), reshape(policy.actions,d,k,b); dims=2)
    # Balance heuristic: every action, regardless of its source, uses the
    # same mixture density. Its uniform component bounds inverse weights.
    log_pi = vcat(reshape(continuous_offline_logprobs(params,uniform),k,b),
                  reshape(Float64.(policy.logprobs),k,b))
    log_u = -d * log(2)
    log_densities = max.(log_u, log_pi) .+ log1p.(exp.(-abs.(log_u .- log_pi))) .- log(2)
    return (;states=repeat(states; inner=(1,2k)), actions=reshape(actions,d,:), log_densities)
end

function _cql_critic(critic, data, targets, proposals, temperature, weight)
    logged = _critic_values(critic, data.states, data.actions)
    q = _critic_values(critic, proposals.states, proposals.actions)
    sampled = reshape(q, size(proposals.log_densities))
    penalty = continuous_cql_penalty(logged, sampled, proposals.log_densities; temperature)
    td = mean(abs2, logged .- targets)
    return td + weight * penalty, td, penalty
end

"""
    continuous_cql_update!(agent::SACAgent, states, actions, rewards, next_states,
                           terminated; weight=1, temperature=1, samples=10,
                           rng=Random.default_rng())

Offline SAC with a conservative penalty on each critic. Each column is a
one-step transition. Supply actions normalized to [-1, 1]. Draw samples
actions each from the uniform box and the current tanh Gaussian at every
current state. Use their equal mixture for importance correction. Both
critics share the detached draws. The integral estimator is unbiased before
the logarithm, with finite-sample bias after it.

Each critic minimizes TD MSE plus weight times its penalty. Temperature T
belongs to the penalty and is independent of SAC's entropy coefficient.
The actor, soft target, optional entropy tuning and Polyak step follow
sac_update!. Return its metrics with total critic losses, plus td1_loss,
td2_loss and the unscaled penalty1 and penalty2. At zero weight skip the
proposals, report zero penalties and consume exactly the SAC random stream.
"""
function continuous_cql_update!(agent::SACAgent, states, actions, rewards, next_states,
                                terminated; weight::Real=1, temperature::Real=1,
                                samples::Integer=10, rng::AbstractRNG=Random.default_rng())
    !(weight isa Bool) && weight >= 0 && isfinite(Float64(weight)) ||
        throw(ArgumentError("weight must be finite and nonnegative"))
    t = _cql_temperature(temperature)
    k = _positive_integer("samples", samples)
    if iszero(weight)
        stats = sac_update!(agent, states, actions, rewards, next_states, terminated; rng)
        return (; stats..., td1_loss=stats.critic1_loss, td2_loss=stats.critic2_loss,
                penalty1=0., penalty2=0.)
    end
    data = _continuous_batch(states, actions, rewards, next_states, terminated, agent.discount)
    alpha = sac_temperature(agent)
    targets = _sac_bootstrap(agent, data, alpha, rng)
    # Keep both proposal generation and TD targets off the critic tape.
    proposals = _cql_proposals(agent.actor, data.states, size(data.actions,1), k, rng)
    terms, gc = _rl_gradient(agent.critics) do critics
        loss1, td1, p1 = _cql_critic(critics[1], data, targets, proposals, t, Float64(weight))
        loss2, td2, p2 = _cql_critic(critics[2], data, targets, proposals, t, Float64(weight))
        (loss1+loss2, loss1, loss2, td1, td2, p1, p2)
    end
    _, loss1, loss2, td1_loss, td2_loss, penalty1, penalty2 = terms
    stats = _sac_finish!(agent, data.states, data.actions, alpha, targets, gc, loss1, loss2, rng)
    return (; stats..., td1_loss, td2_loss, penalty1, penalty2)
end
