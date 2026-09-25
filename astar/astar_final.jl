"""
    JuliaFunAStar

Jerk-limited longitudinal motion search (A*) extracted from the Pluto notebook
`a_star_search.jl`.  States are discrete bins in `(t, s, v, a)`; neighbors are
constant-acceleration steps over `T_STEP` with jerk bounds.

`include` has no search / plot side effects.  Call `search_path` explicitly.
"""
module JuliaFunAStar

using DataStructures: PriorityQueue, enqueue!, dequeue!

export
    SearchLimits,
    Node,
    SearchResult,
    GoalMode,
    GoalHorizon,
    GoalDistance,
    GoalExact,
    quantize,
    neighbor_nodes,
    edge_cost,
    heuristic,
    reach_goal,
    reconstruct_path,
    search_path,
    path_timeseries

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

"""Continuous kinematic sample; equality / hashing use the search lattice."""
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
    # Fall back to continuous equality when no limits are in play; A* uses
    # Dict/Set with an explicit limits-aware hash via SearchKey below.
    return a.t == b.t && a.s == b.s && a.v == b.v && a.a == b.a && a.j == b.j
end

Base.hash(n::Node, h::UInt) = hash((n.t, n.s, n.v, n.a, n.j), h)

"""Limits-aware discrete key so open/closed sets collapse lattice equivalents."""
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
    neighbors = Node{T}[]
    t, s, v, a = current.t, current.s, current.v, current.a
    dt = lim.t_step
    for a_next in range(lim.a_min, lim.a_max; length=lim.a_num)
        t_next = t + dt
        v_next = v + a_next * dt
        s_next = s + v * dt + T(0.5) * a_next * dt * dt
        j_next = (a_next - a) / dt
        if !(lim.v_min <= v_next <= lim.v_max) ||
           !(lim.a_min <= a_next <= lim.a_max) ||
           !(lim.j_min <= j_next <= lim.j_max) ||
           t_next > lim.t_max + eps(T) ||
           s_next < lim.s_min
            continue
        end
        push!(neighbors, Node{T}(t_next, s_next, v_next, T(a_next), j_next))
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
        return abs(current.t - lim.t_max) < t_tol || current.s >= lim.s_max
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
end

"""
    search_path(start, goal; lim=SearchLimits(), max_expansions=200_000)

A* on the longitudinal lattice.  Returns a `SearchResult`; `found=false` and an
empty path when the open set is exhausted or the expansion budget is hit.
"""
function search_path(
    start::Node,
    goal::Node;
    lim::SearchLimits=SearchLimits(),
    max_expansions::Integer=200_000,
    goal_mode::GoalMode=GoalHorizon,
    t_tol=0.1,
)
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

    open_set = PriorityQueue{SearchKey{T},T}()
    start_key = SearchKey(start, limT)
    enqueue!(open_set, start_key, heuristic(start, goal, limT))

    g_costs = Dict{SearchKey{T},T}(start_key => zero(T))
    came_from = Dict{SearchKey{T},SearchKey{T}}()
    closed = Set{SearchKey{T}}()

    expanded = 0
    generated = 1

    while !isempty(open_set)
        current_key = dequeue!(open_set)
        current = current_key.node
        if reach_goal(current, goal, limT; mode=goal_mode, t_tol=t_tol)
            # Reconstruct via keys, then map to nodes.
            key_path = reconstruct_path(came_from, current_key)
            path = [k.node for k in key_path]
            return SearchResult{T}(path, g_costs[current_key], expanded, generated, true)
        end
        push!(closed, current_key)
        expanded += 1
        expanded > max_expansions && break

        for neighbor in neighbor_nodes(current, limT)
            nkey = SearchKey(neighbor, limT)
            nkey in closed && continue
            tentative = g_costs[current_key] + edge_cost(current, neighbor, limT)
            if haskey(open_set, nkey)
                if tentative < g_costs[nkey]
                    came_from[nkey] = current_key
                    g_costs[nkey] = tentative
                    # PriorityQueue has no decrease-key; reinsert via delete.
                    delete!(open_set, nkey)
                    enqueue!(open_set, nkey, tentative + heuristic(neighbor, goal, limT))
                end
            elseif !haskey(g_costs, nkey) || tentative < g_costs[nkey]
                came_from[nkey] = current_key
                g_costs[nkey] = tentative
                enqueue!(open_set, nkey, tentative + heuristic(neighbor, goal, limT))
                generated += 1
            end
        end
    end

    return SearchResult{T}(Node{T}[], typemax(T), expanded, generated, false)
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

end # module
