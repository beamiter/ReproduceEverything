"""
    JuliaFunAStar

Jerk-limited longitudinal motion search (A*), formerly the Pluto notebook
`a_star_search.jl`.  States are discrete bins in `(t, s, v, a)`; neighbors are
constant-acceleration steps over `t_step` with jerk bounds.

`include` has no search / plot side effects.  Call `search_path` explicitly.
"""
module JuliaFunAStar

export
    SearchLimits,
    SearchWorkspace,
    Node,
    SearchResult,
    GoalMode,
    GoalHorizon,
    GoalDistance,
    GoalExact,
    LonActor,
    GapConstraint,
    edge_clearance,
    path_clearance,
    quantize,
    neighbor_nodes,
    edge_cost,
    heuristic,
    reach_goal,
    reconstruct_path,
    search_path,
    actor_s,
    actor_v,
    yield_gap_ok,
    edge_min_gap_to,
    edge_yield_gap_ok,
    ahead_gap_ok,
    path_timeseries,
    path_metrics,
    path_within_limits,
    path_time_consistent,
    path_kinematics_consistent,
    path_edge_cost_sum,
    path_jerk_sign_changes,
    path_accel_sign_changes,
    path_signed_jerk_impulse,
    path_abs_jerk_impulse,
    path_rms_accel,
    path_mean_accel,
    path_rms_velocity,
    path_mean_velocity,
    path_rms_jerk,
    path_time_span,
    path_min_gap_to,
    path_yields_to,
    path_overtakes

"""
Box limits and discretization for the longitudinal search lattice.
"""
struct SearchLimits{T<:AbstractFloat}
    s_step::T
    t_step::T
    v_step::T
    a_step::T
    t_max::T
    s_min::T
    s_max::T
    v_min::T
    v_max::T
    v_cruise::T
    a_min::T
    a_max::T
    a_num::Int
    j_min::T
    j_max::T
    s_weight::T
    t_weight::T
    heuristic_alpha::T
end

function SearchLimits(;
    s_step=0.25,
    t_step=0.25,
    v_step=0.4,
    a_step=0.25,
    t_max=5.0,
    s_min=0.0,
    s_max=100.0,
    v_min=0.0,
    v_max=30.0,
    v_cruise=12.1928,
    a_min=-6.0,
    a_max=5.0,
    a_num=21,
    j_min=-10.0,
    j_max=10.0,
    s_weight=1.0,
    t_weight=2.0,
    heuristic_alpha=1.05,
)
    a_num isa Integer || throw(ArgumentError("a_num must be an integer"))
    a_num = Int(a_num)
    a_num < 2 && throw(ArgumentError("a_num must be >= 2"))
    vals = (
        s_step, t_step, v_step, a_step, t_max, s_min, s_max, v_min, v_max,
        v_cruise, a_min, a_max, j_min, j_max, s_weight, t_weight, heuristic_alpha,
    )
    T = promote_type(Float64, typeof.(vals)...)
    T <: AbstractFloat || throw(ArgumentError("limits must be floating-point"))
    fvals = T.(vals)
    all(isfinite, fvals) || throw(ArgumentError("limits must be finite"))
    s_step, t_step, v_step, a_step, t_max, s_min, s_max, v_min, v_max,
        v_cruise, a_min, a_max, j_min, j_max, s_weight, t_weight, heuristic_alpha =
        fvals
    s_step > 0 && t_step > 0 && v_step > 0 && a_step > 0 ||
        throw(ArgumentError("discretization steps must be positive"))
    t_max > 0 || throw(ArgumentError("t_max must be positive"))
    s_max > s_min || throw(ArgumentError("s_max must exceed s_min"))
    v_max > v_min || throw(ArgumentError("v_max must exceed v_min"))
    a_max > a_min || throw(ArgumentError("a_max must exceed a_min"))
    j_max > j_min || throw(ArgumentError("j_max must exceed j_min"))
    (v_min <= v_cruise <= v_max) ||
        throw(ArgumentError("v_cruise must lie in [v_min, v_max]"))
    return SearchLimits{T}(
        s_step, t_step, v_step, a_step, t_max, s_min, s_max, v_min, v_max,
        v_cruise, a_min, a_max, a_num, j_min, j_max, s_weight, t_weight,
        heuristic_alpha,
    )
end

"""Continuous kinematic sample. The default search uses separate lattice keys."""
struct Node{T<:AbstractFloat}
    t::T
    s::T
    v::T
    a::T
    j::T
end

Node(t, s, v, a, j) = Node(Float64.((t, s, v, a, j))...)

function Node(t, s, v, a, j, ::Type{T}) where {T<:AbstractFloat}
    return Node{T}(T(t), T(s), T(v), T(a), T(j))
end

@inline function _bin(x::Real, step::Real)
    return round(Int, x / step)
end

"""Lattice key `(t,s,v,a)` bins used for hashing and equality."""
function quantize(n::Node, lim::SearchLimits)
    return (
        _bin(n.t, lim.t_step),
        _bin(n.s, lim.s_step),
        _bin(n.v, lim.v_step),
        _bin(n.a, lim.a_step),
    )
end

function Base.:(==)(a::Node, b::Node)
    # Fall back to continuous equality when no limits are in play; the A*
    # search keys its open/closed bookkeeping by lattice bins instead.
    return a.t == b.t && a.s == b.s && a.v == b.v && a.a == b.a && a.j == b.j
end

# Dictionaries follow Julia's floating-point rules for signed zero and NaN.
_node_fields(n::Node) = (n.t, n.s, n.v, n.a, n.j)
Base.isequal(a::Node, b::Node) = isequal(_node_fields(a), _node_fields(b))
Base.hash(n::Node, h::UInt) = hash(_node_fields(n), h)

"""Limits-aware discrete key: equal (and hashed) by its `(t,s,v,a)` lattice bins."""
struct SearchKey{T<:AbstractFloat}
    bins::NTuple{4,Int}
    node::Node{T}
end

function SearchKey(n::Node{T}, lim::SearchLimits) where {T}
    return SearchKey{T}(quantize(n, lim), n)
end

Base.:(==)(a::SearchKey, b::SearchKey) = a.bins == b.bins
Base.hash(k::SearchKey, h::UInt) = hash(k.bins, h)

function _vel_cost(b::Node, lim::SearchLimits)
    return abs(b.v - lim.v_cruise) / lim.v_cruise
end

function _acc_cost(b::Node, lim::SearchLimits)
    acc_desire = zero(b.a)
    acc_norm = max(abs(lim.a_min - acc_desire), abs(lim.a_max - acc_desire))
    return abs(b.a - acc_desire) / acc_norm
end

function _acc_sign_cost(a::Node, b::Node)
    if sign(a.a) * sign(b.a) < 0
        return abs(a.a - b.a)
    end
    return zero(a.a)
end

function _jerk_cost(b::Node, lim::SearchLimits)
    jerk_desire = zero(b.j)
    jerk_norm = max(abs(lim.j_min - jerk_desire), abs(lim.j_max - jerk_desire))
    return abs(b.j - jerk_desire) / jerk_norm
end

"""Stage cost between consecutive nodes (notebook weights)."""
function edge_cost(a::Node, b::Node, lim::SearchLimits)
    return (
        lim.t_weight * abs(a.t - b.t) +
        lim.s_weight * abs(a.s - b.s) +
        0.1 * _acc_cost(b, lim) +
        3.0 * _acc_sign_cost(a, b) +
        3.0 * _jerk_cost(b, lim)
    )
end

"""Admissible-ish time/space heuristic with the notebook's inflation factor."""
function heuristic(current::Node, goal::Node, lim::SearchLimits)
    return lim.heuristic_alpha * (
        lim.t_weight * abs(current.t - goal.t) +
        lim.s_weight * abs(current.s - goal.s)
    )
end

"""Constant-acceleration successors over one `t_step`, filtered by box limits."""
function neighbor_nodes(current::Node{T}, lim::SearchLimits{T}) where {T}
    return _neighbor_nodes!(Node{T}[], current, lim)
end

function _neighbor_nodes!(
    neighbors::Vector{Node{T}},
    current::Node{T},
    lim::SearchLimits{T},
) where {T}
    empty!(neighbors)
    t, s, v, a = current.t, current.s, current.v, current.a
    dt = lim.t_step
    t_next = t + dt
    isfinite(t_next) && t_next > t || return neighbors
    # Successors come from floating-point arithmetic, so a step that lands
    # exactly on a bound (the t_max layer after repeated `t + dt`, braking to
    # v_min = 0, a jerk of exactly j_max) can overshoot it by a few ulps.
    # Admit rounding-level overshoot instead of pruning the boundary state,
    # then snap v and j into the box.
    rtol = sqrt(eps(T))
    t_next > lim.t_max + rtol * dt && return neighbors
    sizehint!(neighbors, min(lim.a_num, 256))
    for a_next in range(lim.a_min, lim.a_max; length=lim.a_num)
        v_next = v + a_next * dt
        s_next = s + v * dt + T(0.5) * a_next * dt * dt
        j_next = (a_next - a) / dt
        all(isfinite, (v_next, s_next, j_next)) || continue
        # Roundoff comes from the local arithmetic and the bound being
        # compared, with a small local allowance for accumulated updates.
        # Unselected accelerations and the horizon cannot relax a bound.
        v_scale = max(abs(v), abs(a_next * dt), abs(a * dt))
        v_lo_tol = 128eps(T) * max(v_scale, abs(lim.v_min))
        v_hi_tol = 128eps(T) * max(v_scale, abs(lim.v_max))
        j_scale = max(abs(a_next), abs(a)) / dt
        j_lo_tol = 8eps(T) * max(j_scale, abs(lim.j_min))
        j_hi_tol = 8eps(T) * max(j_scale, abs(lim.j_max))
        if !(lim.v_min - v_lo_tol <= v_next <= lim.v_max + v_hi_tol) ||
           !(lim.a_min <= a_next <= lim.a_max) ||
           !(lim.j_min - j_lo_tol <= j_next <= lim.j_max + j_hi_tol) ||
           s_next < lim.s_min
            continue
        end
        # Position is quadratic within this constant-acceleration edge.
        # When velocity changes from negative to positive its minimum lies
        # inside the step, even if both sampled positions are admissible.
        if v < 0 < v_next && a_next > 0
            t_min = -v / a_next
            s_at_min = s + (v * t_min) / 2
            s_at_min < lim.s_min && continue
        end
        push!(neighbors, Node{T}(
            t_next,
            s_next,
            clamp(v_next, lim.v_min, lim.v_max),
            T(a_next),
            clamp(j_next, lim.j_min, lim.j_max),
        ))
    end
    return neighbors
end

"""
Goal test modes:

| mode | meaning |
| --- | --- |
| `GoalHorizon` | Notebook default: `t ≈ t_max` or `s ≥ s_max`. |
| `GoalDistance` | Travel distance only: `s ≥ goal.s` (falls back to `s_max` if non-finite). |
| `GoalExact` | Lattice match on `(t,s,v,a)` bins vs `goal`. |
"""
@enum GoalMode begin
    GoalHorizon
    GoalDistance
    GoalExact
end

function reach_goal(
    current::Node,
    goal::Node,
    lim::SearchLimits;
    mode::GoalMode=GoalHorizon,
    t_tol=0.1,
)
    if mode == GoalHorizon
        return current.t == lim.t_max || abs(current.t - lim.t_max) < t_tol || current.s >= lim.s_max
    elseif mode == GoalDistance
        target_s = isfinite(goal.s) ? goal.s : lim.s_max
        return current.s >= target_s
    else  # GoalExact
        return quantize(current, lim) == quantize(goal, lim)
    end
end

function reconstruct_path(came_from::AbstractDict, current)
    path = [current]
    while haskey(came_from, current)
        current = came_from[current]
        push!(path, current)
    end
    return reverse!(path)
end

struct SearchResult{T<:AbstractFloat}
    path::Vector{Node{T}}
    g_cost::T
    expanded::Int
    generated::Int
    found::Bool
    termination::Symbol
end

# Preserve construction of legacy results whose failure reason was not recorded.
SearchResult{T}(path,cost,expanded,generated,found) where {T<:AbstractFloat} =
    SearchResult{T}(path,cost,expanded,generated,found,found ? :goal : :unknown)
SearchResult(path::Vector{Node{T}},cost::T,expanded::Int,generated::Int,found::Bool) where {T} =
    SearchResult{T}(path,cost,expanded,generated,found)

"""
Constant-acceleration longitudinal traffic actor (lead / other vehicle).

```
s(t) = s0 + v0·t + ½ a·t²
v(t) = v0 + a·t
```
"""
struct LonActor{T<:AbstractFloat}
    s0::T
    v0::T
    a::T
    function LonActor{T}(s0, v0, a) where {T<:AbstractFloat}
        s0T, v0T, aT = T(s0), T(v0), T(a)
        all(isfinite, (s0T, v0T, aT)) ||
            throw(ArgumentError("LonActor fields must be finite"))
        return new{T}(s0T, v0T, aT)
    end
end

function LonActor(s0, v0, a=0)
    T = promote_type(Float64, typeof(s0), typeof(v0), typeof(a))
    return LonActor{T}(s0, v0, a)
end

actor_s(actor::LonActor, t::Real) = actor.s0 + actor.v0 * t + (actor.a * t * t) / 2
actor_v(actor::LonActor, t::Real) = actor.v0 + actor.a * t

# Relative-coordinate evaluation keeps sub-ulp gaps when world positions share
# a large offset. Rare cancellation/overflow cases use exact binary rationals,
# so no global BigFloat precision or rounding mode is changed.
@inline function _cancellation(value, terms...)
    all(isfinite, (value, terms...)) || return true
    scale = maximum(abs, terms)
    return scale > 0 && abs(value) <= 64eps(typeof(float(value))) * scale
end

function _traffic_node_gap(node::Node, actor::LonActor)
    all(isfinite, (node.t, node.s, node.v, node.a)) ||
        throw(ArgumentError("traffic node kinematic fields must be finite"))
    t = node.t
    initial = actor.s0 - node.s
    linear = actor.v0 * t
    quadratic = (actor.a * t) * (t / 2)
    value = initial + t * muladd(actor.a, t / 2, actor.v0)
    if _cancellation(value, initial, linear, quadratic) ||
       (iszero(initial) && iszero(linear) && iszero(quadratic) && !iszero(t) &&
        (!iszero(actor.v0) || !iszero(actor.a)))
        Q = Rational{BigInt}
        time = Q(t)
        exact = Q(actor.s0) - Q(node.s) +
            time * (Q(actor.v0) + Q(actor.a) * time / 2)
        value = typeof(value)(exact)
    end
    isfinite(value) || throw(ArgumentError("traffic gap arithmetic must remain finite"))
    return value
end

function _traffic_relative_velocity(node::Node, actor::LonActor)
    initial = actor.v0 - node.v
    change = actor.a * node.t
    value = initial + change
    if _cancellation(value, initial, change)
        Q = Rational{BigInt}
        value = typeof(value)(Q(actor.v0) - Q(node.v) + Q(actor.a) * Q(node.t))
    end
    return value
end

function _traffic_gap_arguments(gap, atol)
    isfinite(gap) && gap >= 0 || throw(ArgumentError("gap must be finite and nonnegative"))
    isfinite(atol) && atol >= 0 || throw(ArgumentError("atol must be finite and nonnegative"))
    return nothing
end

function _edge_min_gap_exact(start::Node, stop::Node, actor::LonActor)
    Q = Rational{BigInt}
    t0, t1 = Q(start.t), Q(stop.t)
    dt = t1 - t0
    actor_position(t) = Q(actor.s0) + t * (Q(actor.v0) + t * Q(actor.a) / 2)
    gap0 = actor_position(t0) - Q(start.s)
    gap1 = actor_position(t1) - Q(stop.s)
    velocity = Q(actor.v0) + Q(actor.a) * t0 - Q(start.v)
    acceleration = Q(actor.a) - Q(stop.a)
    at(t) = gap0 + t * (velocity + t * acceleration / 2)
    minimum_gap = min(gap0, gap1, at(dt))
    if acceleration > 0
        turning_time = -velocity / acceleration
        if 0 < turning_time < dt
            minimum_gap = min(minimum_gap, at(turning_time))
        end
    end
    T = promote_type(typeof(start.t), typeof(stop.t), typeof(actor.s0))
    value = T(minimum_gap)
    isfinite(value) || throw(ArgumentError("edge gap arithmetic must remain finite"))
    return value
end

"""
Return `true` when ego stays at least `gap` behind `actor` at `node.t`
(`s_ego + gap ≤ s_actor`).  Used as a car-following / yield predicate.
"""
function yield_gap_ok(node::Node, actor::LonActor; gap::Real, atol::Real=1e-9)
    _traffic_gap_arguments(gap, atol)
    return _traffic_node_gap(node, actor) >= gap - atol
end

"""
Return `true` when ego is at least `gap` ahead of `actor`
(`s_ego ≥ s_actor + gap`).
"""
function ahead_gap_ok(node::Node, actor::LonActor; gap::Real, atol::Real=1e-9)
    _traffic_gap_arguments(gap, atol)
    return -_traffic_node_gap(node, actor) >= gap - atol
end

"""
    edge_min_gap_to(start, stop, actor)

Minimum signed actor-minus-ego distance on a constant-acceleration search edge.
The interior ego motion starts at `start.s, start.v` and uses `stop.a` until
`stop.t`. Actor motion uses its absolute-time law. Both stored endpoint gaps
and the integrated edge endpoint are included. Times must be finite and
nondecreasing, and the kinematic fields must be finite.

For externally constructed paths, use `path_kinematics_consistent` separately
to verify that stored endpoints agree with the edge motion.
"""
function edge_min_gap_to(start::Node, stop::Node, actor::LonActor)
    all(isfinite, (start.t, start.s, start.v, start.a,
                   stop.t, stop.s, stop.v, stop.a)) ||
        throw(ArgumentError("edge kinematic fields must be finite"))
    dt = stop.t - start.t
    isfinite(dt) && dt >= 0 ||
        throw(ArgumentError("edge times must be finite and nondecreasing"))
    gap0 = _traffic_node_gap(start, actor)
    gap1 = _traffic_node_gap(stop, actor)
    iszero(dt) && return min(gap0, gap1)
    relative_v = _traffic_relative_velocity(start, actor)
    relative_a = actor.a - stop.a
    integrated_gap1 = gap0 + dt * (relative_v + dt * relative_a / 2)
    if _cancellation(integrated_gap1, gap0, relative_v * dt,
                     (relative_a * dt) * (dt / 2))
        return _edge_min_gap_exact(start, stop, actor)
    end
    minimum_gap = min(gap0, gap1, integrated_gap1)
    if relative_a > 0
        turning_time = -relative_v / relative_a
        if 0 < turning_time < dt
            turning_gap = gap0 + turning_time * (relative_v + turning_time * relative_a / 2)
            if _cancellation(turning_gap, gap0, turning_time * relative_v,
                             (relative_a * turning_time) * (turning_time / 2))
                return _edge_min_gap_exact(start, stop, actor)
            end
            minimum_gap = min(minimum_gap, turning_gap)
        end
    end
    return minimum_gap
end

"""
    edge_yield_gap_ok(start, stop, actor; gap, atol=1e-9)

Check the continuous minimum distance from `edge_min_gap_to` against `gap`.
Use this predicate in a search `edge_feasible` callback and with
`path_yields_to(...; continuous=true)` for the same planning and audit rule.
"""
function edge_yield_gap_ok(start::Node, stop::Node, actor::LonActor;
                           gap::Real, atol::Real=1e-9)
    _traffic_gap_arguments(gap, atol)
    return edge_min_gap_to(start, stop, actor) >= gap - atol
end

include("clearance.jl")
include("lookahead.jl")

# Search-lattice bins.  Unlike `quantize`, time counts steps from the start:
# with an off-lattice start time, absolute `round(t / t_step)` can tie-to-even
# two consecutive layers into one bin (t_step = 0.25: t = 0.375 and 0.625 both
# map to 2), and a successor then collides with its closed parent's bin.
@inline function _search_bins(n::Node, t0, lim::SearchLimits)
    return (
        _bin(n.t - t0, lim.t_step),
        _bin(n.s, lim.s_step),
        _bin(n.v, lim.v_step),
        _bin(n.a, lim.a_step),
    )
end

# Binary min-heap of lattice ids keyed by priority, with an array position
# index (`pos[id]`, 0 when not queued).  Push / pop / delete replay the
# percolation of DataStructures.PriorityQueue (including delete = force to the
# root, then pop), so equal priorities dequeue in the same order as before.
struct _OpenHeap{T}
    ids::Vector{Int}
    pri::Vector{T}
    pos::Vector{Int}
end

@inline function _heap_place!(h::_OpenHeap, i::Int, id::Int, p)
    @inbounds h.ids[i] = id
    @inbounds h.pri[i] = p
    @inbounds h.pos[id] = i
    return nothing
end

function _heap_up!(h::_OpenHeap, i::Int)
    @inbounds id, p = h.ids[i], h.pri[i]
    @inbounds while i > 1
        j = i >> 1
        isless(p, h.pri[j]) || break
        _heap_place!(h, i, h.ids[j], h.pri[j])
        i = j
    end
    _heap_place!(h, i, id, p)
end

function _heap_down!(h::_OpenHeap, i::Int)
    n = length(h.ids)
    @inbounds id, p = h.ids[i], h.pri[i]
    @inbounds while (l = 2i) <= n
        r = l + 1
        j = r > n || isless(h.pri[l], h.pri[r]) ? l : r
        isless(h.pri[j], p) || break
        _heap_place!(h, i, h.ids[j], h.pri[j])
        i = j
    end
    _heap_place!(h, i, id, p)
end

function _heap_push!(h::_OpenHeap, id::Int, p)
    push!(h.ids, id)
    push!(h.pri, p)
    n = length(h.ids)
    @inbounds h.pos[id] = n
    _heap_up!(h, n)
end

function _heap_pop!(h::_OpenHeap)
    @inbounds top = h.ids[1]
    last_id, last_p = pop!(h.ids), pop!(h.pri)
    if !isempty(h.ids)
        _heap_place!(h, 1, last_id, last_p)
        _heap_down!(h, 1)
    end
    @inbounds h.pos[top] = 0
    return top
end

function _heap_delete!(h::_OpenHeap, id::Int)
    i = h.pos[id]
    p = h.pri[i]  # bounds-checked: an id that is not queued throws here
    @inbounds while i > 1
        j = i >> 1
        _heap_place!(h, i, h.ids[j], h.pri[j])
        i = j
    end
    _heap_place!(h, 1, id, p)
    _heap_pop!(h)
    return nothing
end

include("workspace.jl")

# A result must outlive reuse of the node pool. Count the parent chain
# first so the owned path needs a fixed-size buffer and no reversal.
function _trace_path(nodes, parent, last_id)
    n = 0
    id = last_id
    while id != 0
        n += 1
        id = parent[id]
    end
    path = similar(nodes, n)
    id = last_id
    for i in n:-1:1
        path[i] = nodes[id]
        id = parent[id]
    end
    return path
end

"""
    search_path(start, goal; lim=SearchLimits(), max_expansions=200_000,
                feasible=nothing, edge_feasible=nothing, traffic=(), optimal=false,
                lookahead=0, workspace=nothing)

A* on the longitudinal lattice.  Returns a `SearchResult`; `found=false` and an
empty path when the open set is exhausted or the expansion budget is hit.
`termination` records `:goal`, `:budget`, `:exhausted`, `:invalid_start`, or
`:rejected_start` (a start excluded by the node predicate).

Pass a `SearchWorkspace()` as `workspace` to reuse storage across sequential
calls. Search options may change between calls. Each result owns its path.

Optional `feasible(node)::Bool` rejects neighbors (and the start, if it fails)
— used for yield / traffic gap constraints.
A non-finite start or a start outside the time, minimum-position, velocity,
acceleration or jerk bounds returns an unsuccessful result before goal testing.
Positions at or beyond s_max remain valid distance-terminal states.
Optional `edge_feasible(current, successor)::Bool` rejects an entire edge after
the successor passes `feasible`, before lattice insertion. It is not called for
a zero-edge start that already meets the goal.

Pass a `GapConstraint` or a tuple or vector of them as `traffic` to enforce
continuous distances to front and rear actors. Every constraint must hold
at the start and along each accepted edge, in addition to both predicates.
Use `path_clearance(path, constraint)` to audit a result.

The default weighted A* keeps one representative per lattice bin. Set
`optimal=true` to keep distinct floating-point `(t,s,v,a)` without bin
merging. Incoming jerk also distinguishes states when `edge_feasible` is
supplied. Node predicates always see the jerk before insertion, and the
returned path retains the jerk of each selected transition.
The default `lookahead=0` for optimal search performs uniform-cost search. A positive depth
bounds the remaining time and distance cost using optimistic reachable
intervals for that many steps. A box missing all possible terminal states
before the horizon can be discarded. The estimate ignores traffic and
callbacks and does not use `heuristic_alpha`.

For nonnegative edge weights and deterministic predicates
the first goal removed from the queue has minimum cost over the generated
discrete actions. The goal test itself is unchanged, including the bin match
of `GoalExact`. This can expand far more states and still obeys the budget.
"""
function search_path(
    start::Node,
    goal::Node;
    lim::SearchLimits=SearchLimits(),
    max_expansions::Integer=200_000,
    goal_mode::GoalMode=GoalHorizon,
    t_tol=0.1,
    feasible=nothing,
    edge_feasible=nothing,
    traffic=(),
    optimal::Bool=false,
    lookahead::Integer=0,
    workspace::Union{Nothing,SearchWorkspace}=nothing,
)
    !(lookahead isa Bool) && 0 <= lookahead <= typemax(Int) ||
        throw(ArgumentError("lookahead must be a nonnegative number of layers"))
    optimal || iszero(lookahead) || throw(ArgumentError("lookahead requires optimal=true"))
    if optimal && (lim.s_weight < 0 || lim.t_weight < 0)
        throw(ArgumentError("optimal search requires nonnegative time and distance weights"))
    end
    if goal_mode == GoalExact && !all(isfinite, (goal.t, goal.s, goal.v, goal.a))
        throw(ArgumentError("GoalExact requires finite t, s, v and a coordinates"))
    end
    if goal_mode == GoalHorizon && !(t_tol isa Real && isfinite(t_tol) && t_tol >= 0)
        throw(ArgumentError("t_tol must be finite and nonnegative"))
    end
    if workspace !== nothing
        T = promote_type(typeof(start.t), typeof(goal.t), typeof(lim.t_step))
        workspace isa SearchWorkspace{T} ||
            throw(ArgumentError("this search requires SearchWorkspace{$T}()"))
        Threads.atomic_cas!(workspace.busy, false, true) &&
            throw(ArgumentError("workspace is already in use by another search"))
    end
    try
        return _search_path(start, goal, lim, max_expansions, goal_mode, t_tol, feasible,
                            edge_feasible, _traffic_rules(traffic), Int(lookahead),
                            Val(optimal), workspace)
    finally
        workspace === nothing || (workspace.busy[] = false)
    end
end

# Once the node predicate has passed, the cheapest prefix dominates all
# others at the same (t,s,v,a). The next jerk is computed from a, and
# only an edge predicate can distinguish the previous jerk in the future.
_search_key(n, t0, lim, ::Val{true}, ::Nothing) = (n.t, n.s, n.v, n.a)
_search_key(n, t0, lim, ::Val{true}, edge) = (n.t, n.s, n.v, n.a, n.j)
_search_key(n, t0, lim, ::Val{false}, edge) = _search_bins(n, t0, lim)

function _search_path(start, goal, lim, max_expansions, goal_mode, t_tol,
                      feasible, edge_feasible, traffic, lookahead, strategy::Val{optimal},
                      workspace) where {optimal}
    max_expansions = Int(max_expansions)
    max_expansions < 1 && throw(ArgumentError("max_expansions must be positive"))
    T = promote_type(typeof(start.t), typeof(goal.t), typeof(lim.t_step))
    start = Node{T}(T(start.t), T(start.s), T(start.v), T(start.a), T(start.j))
    goal = Node{T}(T(goal.t), T(goal.s), T(goal.v), T(goal.a), T(goal.j))
    limT = SearchLimits(;
        s_step=T(lim.s_step),
        t_step=T(lim.t_step),
        v_step=T(lim.v_step),
        a_step=T(lim.a_step),
        t_max=T(lim.t_max),
        s_min=T(lim.s_min),
        s_max=T(lim.s_max),
        v_min=T(lim.v_min),
        v_max=T(lim.v_max),
        v_cruise=T(lim.v_cruise),
        a_min=T(lim.a_min),
        a_max=T(lim.a_max),
        a_num=lim.a_num,
        j_min=T(lim.j_min),
        j_max=T(lim.j_max),
        s_weight=T(lim.s_weight),
        t_weight=T(lim.t_weight),
        heuristic_alpha=T(lim.heuristic_alpha),
    )

    valid_start = all(isfinite, (start.t, start.s, start.v, start.a, start.j)) &&
        0 <= start.t <= limT.t_max && start.s >= limT.s_min &&
        limT.v_min <= start.v <= limT.v_max &&
        limT.a_min <= start.a <= limT.a_max &&
        limT.j_min <= start.j <= limT.j_max
    if !valid_start
        return SearchResult{T}(Node{T}[], typemax(T), 0, 0, false, :invalid_start)
    end

    if (feasible !== nothing && !feasible(start)) || !_traffic_feasible(traffic, start, start)
        return SearchResult{T}(Node{T}[], typemax(T), 0, 0, false, :rejected_start)
    end

    # Heuristic target with the same fallbacks as the goal test: a non-finite
    # goal coordinate would otherwise make every priority Inf/NaN, leaving the
    # expansion order to heap accident.
    h_goal = Node{T}(
        isfinite(goal.t) ? goal.t : limT.t_max,
        isfinite(goal.s) ? goal.s : limT.s_max,
        goal.v, goal.a, goal.j,
    )

    guided = optimal && lookahead > 0
    first_cost = if guided
        bound = _lookahead_priority(start,h_goal,limT,goal_mode,t_tol,zero(T),lookahead)
        bound === nothing &&
            return SearchResult{T}(Node{T}[],typemax(T),0,1,false,:exhausted)
        bound
    else
        optimal ? zero(T) : heuristic(start, h_goal, limT)
    end

    # Each distinct search key gets a dense id on first sight, so a
    # generated neighbor costs one hash probe; g / parent / closed and the heap
    # positions live in arrays indexed by id.
    t0 = start.t
    key = _search_key(start, t0, limT, strategy, edge_feasible)
    ids, buffers = _prepare_search(workspace, start, key, first_cost)
    (; nodes, g_costs, parent, closed, open_set) = buffers
    buffer = buffers.neighbors

    expanded = 0
    generated = 1

    while !isempty(open_set.ids)
        current_id = _heap_pop!(open_set)
        current = nodes[current_id]
        if reach_goal(current, goal, limT; mode=goal_mode, t_tol=t_tol)
            path = _trace_path(nodes, parent, current_id)
            return SearchResult{T}(path, g_costs[current_id], expanded, generated, true, :goal)
        end
        if expanded >= max_expansions
            return SearchResult{T}(Node{T}[], typemax(T), expanded, generated, false, :budget)
        end
        closed[current_id] = true
        expanded += 1
        g_current = g_costs[current_id]

        for neighbor in _neighbor_nodes!(buffer, current, limT)
            feasible !== nothing && !feasible(neighbor) && continue
            edge_feasible !== nothing && !edge_feasible(current, neighbor) && continue
            _traffic_feasible(traffic, current, neighbor) || continue
            new_id = length(nodes) + 1
            next_key = _search_key(neighbor, t0, limT, strategy, edge_feasible)
            id = get!(ids, next_key, new_id)
            id != new_id && closed[id] && !guided && continue
            tentative = g_current + edge_cost(current, neighbor, limT)
            optimal && !isfinite(tentative) && throw(OverflowError("non-finite path cost"))
            id != new_id && !(tentative < g_costs[id]) && continue
            priority = if guided
                bound = _lookahead_priority(neighbor,h_goal,limT,goal_mode,t_tol,tentative,lookahead)
                if bound === nothing
                    id == new_id && delete!(ids,next_key)
                    continue
                end
                bound
            elseif optimal
                tentative
            else
                tentative + heuristic(neighbor, h_goal, limT)
            end
            if id == new_id
                push!(nodes, neighbor)
                push!(g_costs, tentative)
                push!(parent, current_id)
                push!(closed, false)
                push!(open_set.pos, 0)
                generated += 1
            else
                # A cheaper route can reopen a guided state. This only
                # needs admissibility, even if roundoff affects consistency.
                nodes[id] = neighbor
                g_costs[id] = tentative
                parent[id] = current_id
                if closed[id]
                    closed[id] = false
                else
                    _heap_delete!(open_set, id)
                end
            end
            _heap_push!(open_set, id, priority)
        end
    end

    return SearchResult{T}(Node{T}[], typemax(T), expanded, generated, false, :exhausted)
end

"""
    path_timeseries(path) -> NamedTuple

Column vectors `(t, s, v, a, j)` for plotting / logging without Plots.
"""
function path_timeseries(path::AbstractVector{<:Node})
    n = length(path)
    T = n == 0 ? Float64 : typeof(path[1].t)
    t = Vector{T}(undef, n)
    s = Vector{T}(undef, n)
    v = Vector{T}(undef, n)
    a = Vector{T}(undef, n)
    j = Vector{T}(undef, n)
    @inbounds for i in 1:n
        p = path[i]
        t[i] = p.t; s[i] = p.s; v[i] = p.v; a[i] = p.a; j[i] = p.j
    end
    return (; t, s, v, a, j)
end

"""
    path_metrics(path) -> NamedTuple

Summary statistics for a reconstructed A* path: duration `Δt`, distance `Δs`,
peak `|v|` / `|a|` / `|j|`, mean `|v|` / `|a|` / `|j|`, and mean speed
`Δs / Δt` (zero when `Δt == 0`).
"""
function path_metrics(path::AbstractVector{<:Node})
    n = length(path)
    if n == 0
        return (;
            n = 0,
            duration = 0.0,
            distance = 0.0,
            peak_abs_v = 0.0,
            peak_abs_a = 0.0,
            peak_abs_j = 0.0,
            mean_abs_v = 0.0,
            mean_abs_a = 0.0,
            mean_abs_j = 0.0,
            mean_speed = 0.0,
        )
    end
    T = typeof(path[1].t)
    t0, s0 = path[1].t, path[1].s
    tN, sN = path[n].t, path[n].s
    duration = tN - t0
    distance = sN - s0
    peak_v = peak_a = peak_j = zero(T)
    sum_abs_v = sum_abs_a = sum_abs_j = zero(T)
    @inbounds for i in 1:n
        p = path[i]
        av, aa, aj = abs(p.v), abs(p.a), abs(p.j)
        peak_v = max(peak_v, av)
        peak_a = max(peak_a, aa)
        peak_j = max(peak_j, aj)
        sum_abs_v += av
        sum_abs_a += aa
        sum_abs_j += aj
    end
    mean_speed = duration == zero(T) ? zero(T) : distance / duration
    return (;
        n,
        duration,
        distance,
        peak_abs_v = peak_v,
        peak_abs_a = peak_a,
        peak_abs_j = peak_j,
        mean_abs_v = sum_abs_v / n,
        mean_abs_a = sum_abs_a / n,
        mean_abs_j = sum_abs_j / n,
        mean_speed,
    )
end

"""
Return `true` when every node’s `(v, a, j)` lies inside `lim` and position
stays above `s_min`, including quadratic minima inside each constant-acceleration
edge (bounds expanded by `atol`). `s_max` remains a distance terminal condition.
This does not check kinematic consistency. Empty paths are vacuously feasible.
"""
function path_within_limits(
    path::AbstractVector{<:Node},
    lim::SearchLimits;
    atol::Real = 1e-9,
)
    atol >= 0 || throw(ArgumentError("atol must be nonnegative"))
    @inbounds for n in path
        (lim.v_min - atol <= n.v <= lim.v_max + atol) || return false
        (lim.a_min - atol <= n.a <= lim.a_max + atol) || return false
        (lim.j_min - atol <= n.j <= lim.j_max + atol) || return false
        n.s >= lim.s_min - atol || return false
    end
    @inbounds for i in 1:(length(path) - 1)
        a, b = path[i], path[i + 1]
        dt = b.t - a.t
        if a.v < 0 && b.a > 0
            t_min = -a.v / b.a
            if 0 < t_min < dt
                a.s + a.v * t_min / 2 >= lim.s_min - atol || return false
            end
        end
    end
    return true
end

"""
Return `true` when consecutive timestamps advance by `lim.t_step` (within
`atol`).  Paths of length ≤ 1 always pass.
"""
function path_time_consistent(
    path::AbstractVector{<:Node},
    lim::SearchLimits;
    atol::Real = 1e-9,
)
    atol >= 0 || throw(ArgumentError("atol must be nonnegative"))
    length(path) <= 1 && return true
    @inbounds for i in 1:(length(path) - 1)
        abs(path[i + 1].t - path[i].t - lim.t_step) <= atol || return false
    end
    return true
end

"""
    path_kinematics_consistent(path, lim; atol=1e-6)

Return `true` when every consecutive pair obeys the constant-acceleration
lattice used by [`neighbor_nodes`](@ref):

```
v′ = v + a′·Δt
s′ = s + v·Δt + ½ a′·Δt²
j′ = (a′ − a) / Δt
```

with `Δt = lim.t_step`.  Paths of length ≤ 1 always pass.
"""
function path_kinematics_consistent(
    path::AbstractVector{<:Node},
    lim::SearchLimits;
    atol::Real = 1e-6,
)
    atol >= 0 || throw(ArgumentError("atol must be nonnegative"))
    length(path) <= 1 && return true
    dt = lim.t_step
    @inbounds for i in 1:(length(path) - 1)
        a, b = path[i], path[i + 1]
        v_pred = a.v + b.a * dt
        s_pred = a.s + a.v * dt + (dt * dt / 2) * b.a
        j_pred = (b.a - a.a) / dt
        abs(b.v - v_pred) <= atol || return false
        abs(b.s - s_pred) <= atol || return false
        abs(b.j - j_pred) <= atol || return false
    end
    return true
end

"""
    path_edge_cost_sum(path, lim) -> Real

Sum of [`edge_cost`](@ref) along consecutive nodes.  Empty / singleton paths
cost `0`.  On a successful search this should match `SearchResult.g_cost`
(within floating tolerance).
"""
function path_edge_cost_sum(path::AbstractVector{<:Node}, lim::SearchLimits)
    length(path) <= 1 && return zero(typeof(lim.t_step))
    total = zero(typeof(lim.t_step))
    @inbounds for i in 1:(length(path) - 1)
        total += edge_cost(path[i], path[i + 1], lim)
    end
    return total
end

"""
    path_jerk_sign_changes(path) -> Int

Count of consecutive nonzero jerk sign flips along `path` (comfort proxy).
Zero-jerk samples do not flip the remembered sign; empty / singleton → `0`.
"""
function path_jerk_sign_changes(path::AbstractVector{<:Node})
    length(path) <= 1 && return 0
    changes = 0
    prev_sign = 0
    @inbounds for n in path
        s = n.j > 0 ? 1 : (n.j < 0 ? -1 : 0)
        if s != 0
            if prev_sign != 0 && s != prev_sign
                changes += 1
            end
            prev_sign = s
        end
    end
    return changes
end

"""
    path_accel_sign_changes(path) -> Int

Count of consecutive nonzero acceleration sign flips along `path` (braking /
throttle comfort proxy; same skip-zero rule as [`path_jerk_sign_changes`](@ref)).
Empty / singleton → `0`.
"""
function path_accel_sign_changes(path::AbstractVector{<:Node})
    length(path) <= 1 && return 0
    changes = 0
    prev_sign = 0
    @inbounds for n in path
        s = n.a > 0 ? 1 : (n.a < 0 ? -1 : 0)
        if s != 0
            if prev_sign != 0 && s != prev_sign
                changes += 1
            end
            prev_sign = s
        end
    end
    return changes
end

"""
    path_signed_jerk_impulse(path) -> Real

Net jerk×time impulse `Σ j′·Δt` over consecutive samples, using the jerk at
each segment’s head node and `Δt = t′ − t`.  On a kinematics-consistent path
this equals the net acceleration change `a_final − a_initial`.  Empty /
singleton → `0`.
"""
function path_signed_jerk_impulse(path::AbstractVector{<:Node})
    n = length(path)
    n == 0 && return 0.0
    n == 1 && return zero(typeof(path[1].t))
    T = typeof(path[1].t)
    s = zero(T)
    @inbounds for i in 1:(length(path) - 1)
        a, b = path[i], path[i + 1]
        dt = b.t - a.t
        s += b.j * dt
    end
    return s
end

"""
    path_abs_jerk_impulse(path) -> Real

Total absolute jerk effort `Σ |j′|·Δt` (always nonnegative).  Empty /
singleton → `0`.
"""
function path_abs_jerk_impulse(path::AbstractVector{<:Node})
    n = length(path)
    n == 0 && return 0.0
    n == 1 && return zero(typeof(path[1].t))
    T = typeof(path[1].t)
    s = zero(T)
    @inbounds for i in 1:(length(path) - 1)
        a, b = path[i], path[i + 1]
        dt = b.t - a.t
        s += abs(b.j) * dt
    end
    return s
end

"""
    path_rms_velocity(path) -> Real

Root-mean-square velocity `sqrt(Σ v′²·Δt / Σ Δt)` over consecutive samples using
the head-node velocity on each segment.  Empty / singleton → `0`.
"""
function path_rms_velocity(path::AbstractVector{<:Node})
    n = length(path)
    n == 0 && return 0.0
    n == 1 && return zero(typeof(path[1].t))
    T = typeof(path[1].t)
    sum_v2_dt = zero(T)
    sum_dt = zero(T)
    @inbounds for i in 1:(length(path) - 1)
        a, b = path[i], path[i + 1]
        dt = b.t - a.t
        sum_dt += dt
        sum_v2_dt += b.v * b.v * dt
    end
    sum_dt <= zero(T) && return zero(T)
    return sqrt(sum_v2_dt / sum_dt)
end

"""
    path_mean_velocity(path) -> Real

Duration-weighted mean velocity `Σ v′·Δt / Σ Δt` over consecutive samples using
the head-node velocity on each segment.  Empty / singleton → `0`.
"""
function path_mean_velocity(path::AbstractVector{<:Node})
    n = length(path)
    n == 0 && return 0.0
    n == 1 && return zero(typeof(path[1].t))
    T = typeof(path[1].t)
    sum_v_dt = zero(T)
    sum_dt = zero(T)
    @inbounds for i in 1:(length(path) - 1)
        a, b = path[i], path[i + 1]
        dt = b.t - a.t
        sum_dt += dt
        sum_v_dt += b.v * dt
    end
    sum_dt <= zero(T) && return zero(T)
    return sum_v_dt / sum_dt
end

"""
    path_rms_accel(path) -> Real

Root-mean-square acceleration `sqrt(Σ a′²·Δt / Σ Δt)` over consecutive samples
using the head-node acceleration on each segment.  Empty / singleton → `0`.
"""
function path_rms_accel(path::AbstractVector{<:Node})
    n = length(path)
    n == 0 && return 0.0
    n == 1 && return zero(typeof(path[1].t))
    T = typeof(path[1].t)
    sum_a2_dt = zero(T)
    sum_dt = zero(T)
    @inbounds for i in 1:(length(path) - 1)
        a, b = path[i], path[i + 1]
        dt = b.t - a.t
        sum_dt += dt
        sum_a2_dt += b.a * b.a * dt
    end
    sum_dt <= zero(T) && return zero(T)
    return sqrt(sum_a2_dt / sum_dt)
end

"""
    path_mean_accel(path) -> Real

Duration-weighted mean acceleration `Σ a′·Δt / Σ Δt` over consecutive samples
using the head-node acceleration on each segment.  Empty / singleton → `0`.
"""
function path_mean_accel(path::AbstractVector{<:Node})
    n = length(path)
    n == 0 && return 0.0
    n == 1 && return zero(typeof(path[1].t))
    T = typeof(path[1].t)
    sum_a_dt = zero(T)
    sum_dt = zero(T)
    @inbounds for i in 1:(length(path) - 1)
        a, b = path[i], path[i + 1]
        dt = b.t - a.t
        sum_dt += dt
        sum_a_dt += b.a * dt
    end
    sum_dt <= zero(T) && return zero(T)
    return sum_a_dt / sum_dt
end

"""
    path_rms_jerk(path) -> Real

Root-mean-square jerk `sqrt(Σ j′²·Δt / Σ Δt)` over consecutive samples using
the head-node jerk on each segment.  Empty / singleton → `0`.
"""
function path_rms_jerk(path::AbstractVector{<:Node})
    n = length(path)
    n == 0 && return 0.0
    n == 1 && return zero(typeof(path[1].t))
    T = typeof(path[1].t)
    sum_j2_dt = zero(T)
    sum_dt = zero(T)
    @inbounds for i in 1:(length(path) - 1)
        a, b = path[i], path[i + 1]
        dt = b.t - a.t
        sum_dt += dt
        sum_j2_dt += b.j * b.j * dt
    end
    sum_dt <= zero(T) && return zero(T)
    return sqrt(sum_j2_dt / sum_dt)
end

"""
    path_time_span(path) -> Real

Elapsed time `t_final − t_initial` along a reconstructed path.  Empty /
singleton → `0`.
"""
function path_time_span(path::AbstractVector{<:Node})
    n = length(path)
    n == 0 && return 0.0
    n == 1 && return zero(typeof(path[1].t))
    return path[end].t - path[1].t
end

"""
Minimum signed actor-minus-ego gap along `path`. By default only stored
nodes are sampled. With `continuous=true`, include the exact quadratic
minimum on each constant-acceleration edge via `edge_min_gap_to`.
Empty paths return `+Inf`.
"""
function path_min_gap_to(path::AbstractVector{<:Node}, actor::LonActor;
                         continuous::Bool=false)
    isempty(path) && return Inf
    if continuous && length(path) > 1
        g = Inf
        @inbounds for i in 1:(length(path) - 1)
            g = min(g, edge_min_gap_to(path[i], path[i + 1], actor))
        end
        return g
    end
    g = Inf
    @inbounds for n in path
        g = min(g, _traffic_node_gap(n, actor))
    end
    return g
end

"""
Return `true` when every sample keeps at least `gap` behind `actor`
([`yield_gap_ok`](@ref)). With `continuous=true`, check every constant-acceleration
edge including its endpoints with `edge_yield_gap_ok`. Empty paths are vacuously
true. The default preserves point-sampling behavior.
"""
function path_yields_to(
    path::AbstractVector{<:Node},
    actor::LonActor;
    gap::Real,
    atol::Real=1e-9,
    continuous::Bool=false,
)
    _traffic_gap_arguments(gap, atol)
    if continuous
        isempty(path) && return true
        length(path) == 1 &&
            return edge_yield_gap_ok(first(path), first(path), actor; gap, atol)
        @inbounds for i in 1:(length(path) - 1)
            edge_yield_gap_ok(path[i], path[i + 1], actor; gap, atol) || return false
        end
        return true
    end
    @inbounds for n in path
        yield_gap_ok(n, actor; gap=gap, atol=atol) || return false
    end
    return true
end

"""
    path_overtakes(path, actor; clear_gap=0, atol=1e-9) -> NamedTuple

Detect a longitudinal pass: ego starts strictly behind and later reaches at
least `clear_gap` ahead of `actor`.  Returns
`(overtakes::Bool, cross_index::Int, cross_t)` where `cross_index` is the first
index that is ahead (0 if none).

In pure 1D this models an adjacent-lane overtake projected onto `s` (the path
is allowed to cross the actor in `s–t`).
"""
function path_overtakes(
    path::AbstractVector{<:Node},
    actor::LonActor;
    clear_gap::Real=0,
    atol::Real=1e-9,
)
    _traffic_gap_arguments(clear_gap, atol)
    isempty(path) && return (; overtakes=false, cross_index=0, cross_t=NaN)
    started_behind = _traffic_node_gap(first(path), actor) > atol
    started_behind || return (; overtakes=false, cross_index=0, cross_t=NaN)
    @inbounds for i in eachindex(path)
        n = path[i]
        if ahead_gap_ok(n, actor; gap=clear_gap, atol=atol)
            return (; overtakes=true, cross_index=i, cross_t=n.t)
        end
    end
    return (; overtakes=false, cross_index=0, cross_t=NaN)
end

end # module
