# Reachable boxes deliberately ignore jerk, the acceleration grid, traffic
# and callbacks. Use the same arithmetic order and end-velocity clamping as
# _neighbor_nodes! so even roundoff-level accepted states stay in the box.
@inline function _envelope_goal(mode, goal, lim, t_tol, t, lo, hi, vlo, vhi)
    if mode == GoalHorizon
        return t == lim.t_max || abs(t-lim.t_max) < t_tol || hi >= lim.s_max
    elseif mode == GoalDistance
        return hi >= goal.s
    else
        # Avoid converting the outer bounds to Int. An optimistic position
        # can be far beyond the largest bin visited by a real path.
        return round(t/lim.t_step) == round(goal.t/lim.t_step) &&
            round(lo/lim.s_step) <= round(goal.s/lim.s_step) <= round(hi/lim.s_step) &&
            round(vlo/lim.v_step) <= round(goal.v/lim.v_step) <= round(vhi/lim.v_step) &&
            round(lim.a_min/lim.a_step) <= round(goal.a/lim.a_step) <= round(lim.a_max/lim.a_step)
    end
end

# Return a lower bound on total cost through the earliest possible
# terminal layer, or nothing if no terminal state can still be reached.
function _lookahead_priority(node::Node{T}, goal, lim, mode, t_tol, cost, depth) where T
    reach_goal(node, goal, lim; mode, t_tol) && return cost
    t = node.t
    lo = hi = node.s
    vlo = vhi = node.v
    dt = lim.t_step
    last_time = lim.t_max + sqrt(eps(T))*dt
    lower_step = T(0.5) * lim.a_min * dt * dt
    upper_step = T(0.5) * lim.a_max * dt * dt
    for _ in 1:depth
        next_t = t+dt
        isfinite(next_t) && t < next_t <= last_time || return nothing
        if mode == GoalExact && round(next_t/dt) > round(goal.t/dt)
            return nothing
        end
        left = lo + vlo*dt + lower_step
        right = hi + vhi*dt + upper_step
        # An overflow of an envelope endpoint need not affect all actual
        # states. Widen the offending bound instead of discarding the box.
        left = isfinite(left) ? max(left,lim.s_min) : lim.s_min
        right = isfinite(right) ? right : T(Inf)
        right < left && return nothing
        vlo = clamp(vlo + lim.a_min*dt, lim.v_min, lim.v_max)
        vhi = clamp(vhi + lim.a_max*dt, lim.v_min, lim.v_max)
        # Lower-bound the displacement by the distance between consecutive
        # position intervals. Add edge by edge in the same order as g_cost.
        distance = max(zero(T), left-hi, lo-right)
        spatial = iszero(lim.s_weight) ? zero(T) : lim.s_weight*distance
        cost += lim.t_weight*(next_t-t) + spatial
        t, lo, hi = next_t, left, right
        _envelope_goal(mode,goal,lim,t_tol,t,lo,hi,vlo,vhi) && return cost
    end
    next_t = t+dt
    isfinite(next_t) && t < next_t <= last_time || return nothing
    return cost
end
