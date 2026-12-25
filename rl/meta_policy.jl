function _inner_ascent(m,theta,start,rate,steps,record)
    history = NamedTuple[]
    for _ in 1:steps
        snapshot = _pg_snapshot(m,theta,start)
        record && push!(history,snapshot)
        theta = snapshot.theta .+ rate .* snapshot.stats.gradient
        all(isfinite,theta) || throw(ArgumentError("non-finite adapted logits"))
    end
    return theta,history
end

"""
    adapt_policy(mdp, logits, start; inner_lr=0.5, steps=1)

Return task-adapted logits after exact expected-return gradient ascent
in a finite discounted support MDP. Do not change the initialization.
"""
function adapt_policy(m::FiniteMDP,logits,start;inner_lr::Real=0.5,steps::Integer=1)
    rate = _discrete_positive("inner_lr",inner_lr)
    return first(_inner_ascent(m,logits,start,rate,_positive_integer("steps",steps),false))
end

"""
    meta_policy_gradient(logits, tasks; method=:maml, inner_lr=0.5, steps=1)

Full-batch meta-learning for finite MDPs with a common logit table shape.
Each task is (mdp=..., start=...) with an optional query=(mdp=..., start=...)
for evaluation after adaptation. Without query, use the same task. Tasks
have equal weight. This uses exact model expectations, not sampled returns.

:maml differentiates through all inner steps. :fomaml omits their
Jacobians. :reptile uses the adapted minus initial logits independently
of the query. Return the mean ascent direction and mean query returns
before and after adaptation. Only :maml is the exact meta-gradient.
"""
function meta_policy_gradient(logits,tasks;method::Symbol=:maml,inner_lr::Real=0.5,
                              steps::Integer=1)
    method in (:maml,:fomaml,:reptile) || throw(ArgumentError("unknown meta-learning method"))
    rate = _discrete_positive("inner_lr",inner_lr)
    n = _positive_integer("steps",steps)
    (tasks isa AbstractVector || tasks isa Tuple) && !isempty(tasks) ||
        throw(ArgumentError("expected a nonempty task collection"))
    direction = zeros(size(logits))
    before = after = 0.0
    for task in tasks
        query = get(task,:query,task)
        initial = policy_gradient(query.mdp,logits,query.start)
        theta,history = _inner_ascent(task.mdp,logits,task.start,rate,n,method==:maml)
        adapted = policy_gradient(query.mdp,theta,query.start)
        g = method==:reptile ? theta .- logits : adapted.gradient
        # d(theta + alpha * grad J)/dtheta = I + alpha * H.
        # Apply each symmetric Jacobian to the upstream vector in reverse.
        for snapshot in Iterators.reverse(history)
            g = g .+ rate .* _pg_hvp(task.mdp,snapshot,g)
        end
        direction .+= g ./ length(tasks)
        before += initial.objective/length(tasks)
        after += adapted.objective/length(tasks)
    end
    isfinite(before) && isfinite(after) && all(isfinite,direction) ||
        throw(ArgumentError("non-finite meta-learning result"))
    return (;direction,before,after)
end

"""Apply one simultaneous outer ascent step. Return the pre-update meta statistics."""
function meta_policy_update!(logits::AbstractMatrix{T},tasks;outer_lr::Real=0.1,
                             kwargs...) where {T<:AbstractFloat}
    rate = _discrete_positive("outer_lr",outer_lr)
    stats = meta_policy_gradient(logits,tasks;kwargs...)
    candidate = T.(logits .+ rate .* stats.direction)
    all(isfinite,candidate) || throw(ArgumentError("non-finite meta update"))
    logits .= candidate
    return stats
end
