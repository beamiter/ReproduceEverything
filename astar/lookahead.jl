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
        drift_lo, drift_hi = vlo*dt, vhi*dt
        mid_lo, mid_hi = lo+drift_lo, hi+drift_hi
        left, right = mid_lo+lower_step, mid_hi+upper_step
        # Each real edge uses the *same* starting position twice:
        # (s + v*dt + acceleration_step) - s. Even overlapping position
        # boxes can therefore require substantial travel. Allow one ulp
        # for each rounded position addition, before clipping the box.
        travel = zero(T)
        if T === Float64 && !iszero(lim.s_weight)
            scale = max(abs(mid_lo), abs(mid_hi), abs(left), abs(right))
            if isfinite(scale)
                slack = 2eps(scale)
                # Round the drift allowance outwards. The final addition
                # rounds monotonically with the actual signed displacement.
                travel = max(prevfloat(drift_lo-slack) + lower_step,
                             prevfloat(-drift_hi-slack) - upper_step)
            end
        end
        # An overflow of an envelope endpoint need not affect all actual
        # states. Widen the offending bound instead of discarding the box.
        left = isfinite(left) ? max(left,lim.s_min) : lim.s_min
        right = isfinite(right) ? right : T(Inf)
        right < left && return nothing
        vlo = clamp(vlo + lim.a_min*dt, lim.v_min, lim.v_max)
        vhi = clamp(vhi + lim.a_max*dt, lim.v_min, lim.v_max)
        # Keep the interval separation as a second bound in either
        # direction. Add edge by edge in the same order as g_cost.
        distance = max(zero(T), left-hi, lo-right, travel)
        spatial = iszero(lim.s_weight) ? zero(T) : lim.s_weight*distance
        cost += lim.t_weight*(next_t-t) + spatial
        t, lo, hi = next_t, left, right
        _envelope_goal(mode,goal,lim,t_tol,t,lo,hi,vlo,vhi) && return cost
    end
    next_t = t+dt
    isfinite(next_t) && t < next_t <= last_time || return nothing
    return cost
end
