"""
    GapConstraint(actor; side=:front, gap, headway=0, atol=1e-9)

A fixed ordering relative to one longitudinal actor. With `side=:front`
the actor leads and ego follows. With `side=:rear` ego leads. The required
distance is `gap + headway * max(follower_velocity, 0)`. The clearance is
the signed leader-minus-follower distance less this requirement. The actor
keeps its absolute-time motion, including reversals. Units are those of
the search bounds (typically metres and seconds).
"""
struct GapConstraint{T<:AbstractFloat}
    actor::LonActor{T}
    side::Symbol
    gap::T
    headway::T
    atol::T

    function GapConstraint(actor::LonActor; side::Symbol=:front, gap::Real,
                           headway::Real=0, atol::Real=1e-9)
        side in (:front, :rear) || throw(ArgumentError("side must be :front or :rear"))
        T = promote_type(Float64, typeof(actor.s0), typeof(gap), typeof(headway), typeof(atol))
        g, h, tol = T(gap), T(headway), T(atol)
        _traffic_gap_arguments(g, tol)
        isfinite(h) && h >= 0 || throw(ArgumentError("headway must be finite and nonnegative"))
        return new{T}(LonActor{T}(actor.s0, actor.v0, actor.a), side, g, h, tol)
    end
end

# A node and the two ends of the integrated edge may have different velocities.
# Keep the position difference in local coordinates even for the stored end.
@inline function _clearance_node(::Type{T}, x, c) where T
    actor = c.actor
    t = T(x.t)
    position = T(actor.s0) - T(x.s)
    velocity = T(actor.v0)
    change = T(actor.a) * t
    separation = position + t * (velocity + change / 2)
    front = c.side === :front
    follower = front ? T(x.v) : velocity + change
    distance = front ? separation : -separation
    margin = distance - T(c.gap) - T(c.headway) * max(follower, zero(T))
    scale = max(abs(position), abs(velocity*t), abs(change*t/2), T(c.gap),
                T(c.headway) * (front ? abs(follower) : max(abs(velocity), abs(change))))
    return (; margin, distance, follower, scale)
end

# The margin is the lower envelope of q and q - headway * v, where q is
# quadratic and v is affine. Its minimum is the smaller of the two minima.
# Only the endpoints and (for positive curvature) two vertices can win.
function _clearance_minimum(::Type{T}, x, y, c) where T
    t0, t1 = T(x.t), T(y.t)
    dt = t1 - t0
    first = _clearance_node(T, x, c)
    last = _clearance_node(T, y, c)
    best = (margin=first.margin, time=t0, source=:start)
    if last.margin < best.margin
        best = (margin=last.margin, time=t1, source=:stored_end)
    end
    scale = max(first.scale, last.scale)
    iszero(dt) && return best, scale, scale

    front = c.side === :front
    a = T(c.actor.a)
    b = T(y.a)
    dv = T(c.actor.v0) - T(x.v)
    velocity = dv + a*t0
    acceleration = a - b
    slope = front ? velocity : -velocity
    curvature = front ? acceleration : -acceleration
    follower_accel = front ? b : a
    g, h = T(c.gap), T(c.headway)
    scale = max(scale, abs(dv*dt), abs(a*t0*dt), abs(curvature*dt*dt/2),
                h * abs(follower_accel*dt))
    function margin_at(u)
        distance = first.distance + u * (slope + u * curvature / 2)
        follower = first.follower + u * follower_accel
        return distance - g - h * max(follower, zero(T))
    end
    integrated = margin_at(dt)
    if integrated < best.margin
        best = (margin=integrated, time=t1, source=:integrated_end)
    end
    # Keep track of almost tied minima at different times. World-scale
    # distances can round distinct margins to the same floating-point value.
    separation = abs(first.margin - min(last.margin, integrated))
    if curvature > 0
        for linear in (slope, slope - h * follower_accel)
            u = -linear / curvature
            if 0 < u < dt
                margin = margin_at(u)
                if t0+u != best.time
                    separation = min(separation, abs(margin - best.margin))
                end
                if margin < best.margin || (margin == best.margin && t0+u < best.time)
                    best = (margin=margin, time=t0+u, source=:interior)
                end
            end
        end
    end
    return best, scale, separation
end

# Re-evaluate the entire expression before rounding when terms nearly cancel,
# including the threshold comparison and the follower's velocity.
@noinline function _exact_clearance(::Type{T}, x, y, c) where T
    best, _, _ = _clearance_minimum(Rational{BigInt}, x, y, c)
    margin = T(best.margin)
    isfinite(margin) || throw(ArgumentError("clearance arithmetic must remain finite"))
    return (; margin, time=T(best.time), best.source,
            feasible=best.margin >= -Rational{BigInt}(c.atol))
end

"""
    edge_clearance(start, stop, constraint)

Return the minimum continuous `margin`, its earliest absolute `time`, the
`source` (`:start`, `:stored_end`, `:integrated_end`, or `:interior`) and
a `feasible` flag accounting for the constraint tolerance. Include both
stored nodes and motion from the start under the successor acceleration.
Use `path_kinematics_consistent` separately for external paths.
"""
function edge_clearance(start::Node, stop::Node, c::GapConstraint)
    all(isfinite, (start.t, start.s, start.v, start.a, stop.t, stop.s, stop.v, stop.a)) ||
        throw(ArgumentError("edge kinematic fields must be finite"))
    isfinite(stop.t - start.t) && stop.t >= start.t ||
        throw(ArgumentError("edge times must be finite and nondecreasing"))
    return _edge_clearance(start, stop, c, Val(true))
end

# The search only needs the sign at -atol. In a diagnostic report the
# magnitude near zero matters too. This distinction keeps exact arithmetic
# out of the search hot path for ordinary equality with a positive tolerance.
@inline function _edge_clearance(start, stop, c, ::Val{diagnose}) where diagnose
    T = promote_type(typeof(start.t), typeof(stop.t), typeof(c.gap))
    best, scale, separation = _clearance_minimum(T, start, stop, c)
    # Even the scale can underflow for a product of two tiny inputs.
    scale = max(scale, floatmin(T))
    if _cancellation(best.margin + c.atol, scale, c.atol) ||
       (diagnose && (_cancellation(best.margin, scale) || _cancellation(separation, scale) ||
                     (best.source === :interior && _cancellation(best.time, start.t))))
        return _exact_clearance(T, start, stop, c)
    end
    return (; best..., feasible=best.margin >= -c.atol)
end

"""
    path_clearance(path, constraint)

Report the worst `edge_clearance` and the one-based `edge` number on a
nonempty path. Ties prefer the earliest occurrence. A singleton has edge
number zero. Apply separately to each member of a set of constraints.
"""
function path_clearance(path::AbstractVector{<:Node}, c::GapConstraint)
    isempty(path) && throw(ArgumentError("a clearance audit needs at least one node"))
    length(path) == 1 && return (; edge_clearance(first(path), first(path), c)..., edge=0)
    previous = first(path)
    worst = nothing
    for (i, node) in enumerate(Iterators.drop(path, 1))
        result = edge_clearance(previous, node, c)
        if worst === nothing || _lower_clearance(path, worst, result, previous, node, c)
            worst = (; result..., edge=i)
        end
        previous = node
    end
    return something(worst)
end

# Consecutive margins can be indistinguishable after conversion back to
# the reported type. Compare the underlying quadratics for close calls.
function _lower_clearance(path, worst, result, x, y, c)
    result.feasible == worst.feasible || return !result.feasible
    if result.time != worst.time && (result.margin == worst.margin ||
       _cancellation(result.margin - worst.margin, result.margin, worst.margin))
        Q = Rational{BigInt}
        i = firstindex(path) + worst.edge - 1
        old = first(_clearance_minimum(Q, path[i], path[i+1], c))
        new = first(_clearance_minimum(Q, x, y, c))
        return new.margin < old.margin
    end
    return result.margin < worst.margin
end

_traffic_rules(c::GapConstraint) = (c,)
_traffic_rules(::Nothing) = ()
function _traffic_rules(rules)
    rules isa Union{Tuple,AbstractVector} && all(c -> c isa GapConstraint, rules) ||
        throw(ArgumentError("traffic must contain GapConstraint values"))
    return rules
end

@inline function _traffic_feasible(rules, x, y)
    for c in rules
        _edge_clearance(x, y, c, Val(false)).feasible || return false
    end
    return true
end
