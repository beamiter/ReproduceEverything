# Bounded CPU comparison of A* longitudinal search bookkeeping; no saved data required.
# Run: JULIA_NUM_THREADS=1 julia --startup-file=no --project=astar benchmarks/astar_search.jl
# Quick path/semantics check: append --smoke (smaller failure budget, one measurement).
# The reference is the exact pre-Batch-H implementation (commit 95b6c9a): SearchKey-keyed
# PriorityQueue / Dict / Set bookkeeping and a freshly allocated neighbor list per expansion.
# The scenarios are fixed workloads from astar/astar_final_test.jl. On them the Batch H
# boundary, heuristic-target and start-time fixes leave the lattice unchanged, so both
# implementations must return bit-identical paths, costs and counters. Results are local
# timing observations of the search alone.
using Statistics
using DataStructures: PriorityQueue, enqueue!, dequeue!
include(joinpath(@__DIR__, "..", "astar", "astar_final.jl"))
using .JuliaFunAStar
using .JuliaFunAStar: SearchKey

# Exact pre-round implementation, retained only as a benchmark reference.
function previous_neighbor_nodes(current::Node{T}, lim::SearchLimits{T}) where {T}
    neighbors = Node{T}[]
    t, s, v, a = current.t, current.s, current.v, current.a
    dt = lim.t_step
    t_next = t + dt
    t_next > lim.t_max + eps(T) && return neighbors
    sizehint!(neighbors, min(lim.a_num, 256))
    for a_next in range(lim.a_min, lim.a_max; length=lim.a_num)
        v_next = v + a_next * dt
        s_next = s + v * dt + T(0.5) * a_next * dt * dt
        j_next = (a_next - a) / dt
        if !(lim.v_min <= v_next <= lim.v_max) ||
           !(lim.a_min <= a_next <= lim.a_max) ||
           !(lim.j_min <= j_next <= lim.j_max) ||
           s_next < lim.s_min
            continue
        end
        push!(neighbors, Node{T}(t_next, s_next, v_next, T(a_next), j_next))
    end
    return neighbors
end
function previous_search_path(
    start::Node,
    goal::Node;
    lim::SearchLimits=SearchLimits(),
    max_expansions::Integer=200_000,
    goal_mode::GoalMode=GoalHorizon,
    t_tol=0.1,
    feasible=nothing,
)
    max_expansions = Int(max_expansions)
    max_expansions < 1 && throw(ArgumentError("max_expansions must be positive"))
    T = promote_type(typeof(start.t), typeof(goal.t), typeof(lim.t_step))
    start = Node{T}(T(start.t), T(start.s), T(start.v), T(start.a), T(start.j))
    goal = Node{T}(T(goal.t), T(goal.s), T(goal.v), T(goal.a), T(goal.j))
    limT = SearchLimits(;
        s_step=T(lim.s_step), t_step=T(lim.t_step), v_step=T(lim.v_step),
        a_step=T(lim.a_step), t_max=T(lim.t_max), s_min=T(lim.s_min),
        s_max=T(lim.s_max), v_min=T(lim.v_min), v_max=T(lim.v_max),
        v_cruise=T(lim.v_cruise), a_min=T(lim.a_min), a_max=T(lim.a_max),
        a_num=lim.a_num, j_min=T(lim.j_min), j_max=T(lim.j_max),
        s_weight=T(lim.s_weight), t_weight=T(lim.t_weight),
        heuristic_alpha=T(lim.heuristic_alpha),
    )
    if feasible !== nothing && !feasible(start)
        return SearchResult{T}(Node{T}[], typemax(T), 0, 0, false)
    end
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
            key_path = reconstruct_path(came_from, current_key)
            path = [k.node for k in key_path]
            return SearchResult{T}(path, g_costs[current_key], expanded, generated, true)
        end
        expanded >= max_expansions && break
        push!(closed, current_key)
        expanded += 1
        for neighbor in previous_neighbor_nodes(current, limT)
            feasible !== nothing && !feasible(neighbor) && continue
            nkey = SearchKey(neighbor, limT)
            nkey in closed && continue
            tentative = g_costs[current_key] + edge_cost(current, neighbor, limT)
            if haskey(open_set, nkey)
                if tentative < g_costs[nkey]
                    came_from[nkey] = current_key
                    g_costs[nkey] = tentative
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

all(==("--smoke"), ARGS) || throw(ArgumentError("only --smoke is supported"))
const SMOKE = "--smoke" in ARGS
const WARMUPS = SMOKE ? 1 : 3
const REPEATS = SMOKE ? 1 : 15
const FAIL_BUDGET = SMOKE ? 2_000 : 80_000

# Fixed workloads copied from the test suite (deterministic; no RNG involved).
function scenarios()
    lim_cruise = SearchLimits(t_max=5.0, s_max=80.0, a_num=11, v_cruise=12.2148)
    lim_launch = SearchLimits(t_max=6.0, s_max=100.0, a_num=11, v_min=0.0, v_max=20.0,
        v_cruise=10.0, a_min=-4.0, a_max=3.5, j_min=-6.0, j_max=6.0)
    lim_yield = SearchLimits(t_max=5.0, s_max=100.0, a_num=11, v_min=0.0, v_max=25.0,
        v_cruise=10.0, a_min=-6.0, a_max=3.0, j_min=-10.0, j_max=10.0)
    lim_ot = SearchLimits(t_max=6.0, s_max=120.0, a_num=11, v_min=0.0, v_max=28.0,
        v_cruise=18.0, a_min=-4.0, a_max=4.0, j_min=-8.0, j_max=8.0)
    lead = LonActor(28.0, 8.0, 0.0)
    other = LonActor(15.0, 9.0, 0.0)
    yield_ok = n -> yield_gap_ok(n, lead; gap=6.0)
    invade_target = actor_s(lead, lim_yield.t_max) - 1.0
    return [
        (name="cruise_horizon", start=Node(0.0, 0.0, 12.2148, 0.0, 0.0),
         goal=Node(5.0, 17.6424, 0.0, 0.0, 0.0), kw=(lim=lim_cruise, max_expansions=50_000)),
        (name="launch_distance", start=Node(0.0, 0.0, 0.0, 0.0, 0.0),
         goal=Node(6.0, 20.0, 10.0, 0.0, 0.0),
         kw=(lim=lim_launch, goal_mode=GoalDistance, max_expansions=80_000)),
        (name="yield_feasible", start=Node(0.0, 0.0, 16.0, 0.0, 0.0),
         goal=Node(5.0, 80.0, 0.0, 0.0, 0.0),
         kw=(lim=lim_yield, max_expansions=80_000, feasible=yield_ok)),
        (name="overtake_distance", start=Node(0.0, 0.0, 14.0, 0.0, 0.0),
         goal=Node(6.0, actor_s(other, lim_ot.t_max) + 6.0, 0.0, 0.0, 0.0),
         kw=(lim=lim_ot, goal_mode=GoalDistance, max_expansions=100_000)),
        (name="gated_budget_fail", start=Node(0.0, 0.0, 16.0, 0.0, 0.0),
         goal=Node(5.0, invade_target, 0.0, 0.0, 0.0),
         kw=(lim=lim_yield, goal_mode=GoalDistance, max_expansions=FAIL_BUDGET,
             feasible=yield_ok)),
    ]
end

run_previous(sc) = previous_search_path(sc.start, sc.goal; sc.kw...)
run_current(sc) = search_path(sc.start, sc.goal; sc.kw...)
identical(a, b) = a.found == b.found && a.g_cost === b.g_cost && a.expanded == b.expanded &&
    a.generated == b.generated && length(a.path) == length(b.path) && all(a.path .=== b.path)
function measure(run, sc)
    for _ in 1:WARMUPS
        run(sc)
    end
    timings = [@elapsed(run(sc)) for _ in 1:REPEATS]
    return median(timings), @allocated(run(sc))
end

const SCENARIOS = scenarios()
for sc in SCENARIOS
    identical(run_previous(sc), run_current(sc)) ||
        error("$(sc.name): previous and current searches differ")
end
println("Julia=", VERSION, " threads=", Threads.nthreads(), " warmups=", WARMUPS,
        " repeats=", REPEATS, " statistic=median failure_budget=", FAIL_BUDGET)
println("identical_paths_costs_counters=true (bitwise Node equality, g_cost ===)")
for sc in SCENARIOS
    local r = run_current(sc)
    local t_old, b_old = measure(run_previous, sc)
    local t_new, b_new = measure(run_current, sc)
    println(sc.name, " found=", r.found, " expanded=", r.expanded, " generated=", r.generated,
            " previous_median_ms=", round(1000t_old; digits=3),
            " current_median_ms=", round(1000t_new; digits=3),
            " speedup=", round(t_old / t_new; digits=2),
            " previous_allocated_bytes=", b_old, " current_allocated_bytes=", b_new)
end
