# V-trace on contiguous unrolls. A column may contain multiple episodes.
function _vtrace_flags(rewards, terminated, truncated)
    ndims(rewards) in (1,2) && !isempty(rewards) ||
        throw(DimensionMismatch("expected a vector or time × batch matrix"))
    size(terminated) == size(truncated) == size(rewards) ||
        throw(DimensionMismatch("episode flags must match rewards"))
    Base.require_one_based_indexing(rewards, terminated, truncated)
    return _episode_flags("terminated",terminated), _episode_flags("truncated",truncated)
end

"""
    vtrace_targets(rewards, values, bootstrap_values, terminated, logprobs,
                   behavior_logprobs; truncated, discount=0.99, lambda=1,
                   rho_clip=1, c_clip=1, pg_rho_clip=1)

Value targets and policy advantages for a categorical IMPALA learner.
Arrays are time vectors or time × batch matrices. Log probabilities are
for the sampled actions under the current policy and the collecting policy.
Each column is contiguous until a termination, truncation or the end.
Only nonterminal breaks need bootstrap_values[t,b], evaluated on the
actual next observation before reset. Other entries may be NaN.
"""
function vtrace_targets(rewards,values,bootstrap_values,terminated,logprobs,behavior_logprobs;
                        truncated=falses(size(rewards)),discount::Real=0.99,lambda::Real=1,
                        rho_clip::Real=1,c_clip::Real=1,pg_rho_clip::Real=1)
    done,cut = _vtrace_flags(rewards,terminated,truncated)
    for x in (values,bootstrap_values,logprobs,behavior_logprobs)
        size(x) == size(rewards) || throw(DimensionMismatch("V-trace inputs must match rewards"))
        Base.require_one_based_indexing(x)
    end
    0 <= discount <= 1 && 0 <= lambda <= 1 ||
        throw(ArgumentError("discount and lambda must be in [0,1]"))
    gamma, decay = Float64(discount),Float64(lambda)
    limit = _discrete_positive("rho_clip",rho_clip)
    trace = _discrete_positive("c_clip",c_clip)
    policy = _discrete_positive("pg_rho_clip",pg_rho_clip)
    trace <= min(1,limit) || throw(ArgumentError("c_clip must not exceed 1 or rho_clip"))
    targets = zeros(Float64,size(rewards))
    advantages = similar(targets)
    for b in axes(rewards,2), t in reverse(axes(rewards,1))
        r,v = Float64(rewards[t,b]),Float64(values[t,b])
        lp,old = Float64(logprobs[t,b]),Float64(behavior_logprobs[t,b])
        isfinite(r) && isfinite(v) || throw(ArgumentError("invalid reward or value"))
        lp <= 0 && isfinite(old) && old <= 0 ||
            throw(ArgumentError("expected log probabilities with finite behavior log probability"))
        # Clip in log space before exponentiation, even for very stale policies.
        d = lp-old
        rho = exp(min(log(limit),d))
        pg = exp(min(log(policy),d))
        carry = 0.0
        next_target = 0.0
        if !done[t,b] && !iszero(gamma)
            if cut[t,b] || t == size(rewards,1)
                next_target = Float64(bootstrap_values[t,b])
                isfinite(next_target) || throw(ArgumentError("missing active bootstrap value"))
                carry = gamma*rho*next_target
            else
                next_target = targets[t+1,b]
                c = decay*exp(min(log(trace),d))
                # Combine coefficients of V[t+1] first. When rho=c the
                # baseline cancels exactly, even for a very large baseline.
                carry = gamma*((rho-c)*Float64(values[t+1,b]) + c*next_target)
            end
        end
        targets[t,b] = _reward_sum3((1-rho)*v,rho*r,carry)
        advantages[t,b] = iszero(pg) ? 0.0 : pg*_reward_sum3(r,gamma*next_target,-v)
        isfinite(targets[t,b]) && isfinite(advantages[t,b]) ||
            throw(ArgumentError("non-finite V-trace result"))
    end
    return (;targets,advantages)
end

"""
    vtrace_update!(model, opt, states, actions, rewards, behavior_logprobs,
                   next_states, terminated; truncated, value_coefficient=0.5,
                   entropy_coefficient=0.01, ...)

One Flux learner step on an unroll from a possibly stale policy. A
deterministic model maps feature columns to (logits=..., values=...).
State tensors prepend features to the sample axes in vtrace_targets.
Only evaluate next_states at active breaks. Freeze the V-trace recursion
and importance weights before differentiating the actor-critic loss.
"""
function vtrace_update!(model,opt,states,actions,rewards,behavior_logprobs,next_states,terminated;
                        truncated=falses(size(rewards)),discount::Real=0.99,
                        value_coefficient::Real=0.5,entropy_coefficient::Real=0.01,kwargs...)
    done,cut = _vtrace_flags(rewards,terminated,truncated)
    shape = size(rewards)
    states isa AbstractArray{<:Real} && next_states isa AbstractArray{<:Real} &&
        size(states)==size(next_states) && Base.tail(size(states))==shape && !isempty(states) ||
        throw(DimensionMismatch("states must prepend features to reward shape"))
    Base.require_one_based_indexing(states,next_states)
    all(isfinite,states) || throw(ArgumentError("current states must be finite"))
    ids = _rollout_field(actions,shape,"actions")
    x = reshape(states,size(states,1),:)
    output = model(x)
    lp = reshape(action_logprobs(Float64.(output.logits),ids),shape)
    v = reshape(_policy_batch("values",output.values,length(ids)),shape)
    bootstrap = zeros(Float64,shape)
    if !iszero(discount)
        breaks = copy(cut)
        breaks[end,:] .= true
        active = findall(vec(breaks .& .!done))
        if !isempty(active)
            y = reshape(next_states,size(states,1),:)[:,active]
            all(isfinite,y) || throw(ArgumentError("active successor states must be finite"))
            bootstrap[active] = _policy_batch("bootstrap",model(y).values,length(active))
        end
    end
    trace = vtrace_targets(rewards,v,bootstrap,done,lp,behavior_logprobs;
                           truncated=cut,discount,kwargs...)
    result,grad = _rl_gradient(model) do m
        p = m(x)
        actor_critic_loss(Float64.(p.logits),p.values,ids,trace.targets,trace.advantages;
                          value_coefficient,entropy_coefficient)
    end
    Flux.update!(opt,model,grad)
    return (;result...,trace...)
end
