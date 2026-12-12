# Equal-cost discrete planning with and without a reachability bound.
using Statistics
include(joinpath(@__DIR__,"..","astar","astar_final.jl"))
using .JuliaFunAStar

function compare(mode, traffic, name, target, horizon, reps)
    lim = SearchLimits(t_step=.5,t_max=horizon,s_step=.25,v_step=.5,a_step=.5,
                       v_max=12.,v_cruise=6.,s_max=80.,a_min=-2.,a_max=2.,a_num=5,
                       j_min=-6.,j_max=6.)
    start = Node(0,0,6,0,0)
    goal = Node(horizon,target,6,0,0)
    solve(k) = search_path(start,goal;lim,traffic,goal_mode=mode,optimal=true,lookahead=k)
    a,b = solve(0),solve(8)
    @assert a.found == b.found && a.g_cost == b.g_cost
    @assert a.termination != :budget && b.termination != :budget
    for r in (a,b)
        r.found || continue
        @assert path_kinematics_consistent(r.path,lim)
        @assert path_edge_cost_sum(r.path,lim) == r.g_cost
        @assert all(rule->path_clearance(r.path,rule).feasible,traffic)
    end
    # Interleave orders so neither method consistently runs first.
    elapsed = (Float64[],Float64[])
    for i in 1:reps
        for j in (isodd(i) ? (1,2) : (2,1))
            dt = @elapsed result = solve(j==1 ? 0 : 8)
            @assert result.g_cost == a.g_cost
            push!(elapsed[j],dt)
        end
    end
    old,new = median.(elapsed)
    bytes0, bytes8 = (@allocated solve(0)), (@allocated solve(8))
    println("scenario=$name reachable=$(a.found) cost=$(a.g_cost) uniform=$(a.expanded)",
            " guided=$(b.expanded) uniform_ms=$(old*1e3) guided_ms=$(new*1e3)",
            " speedup=$(old/new) uniform_bytes=$bytes0 guided_bytes=$bytes8")
end

isempty(ARGS) || ARGS==["--smoke"] || error("use --smoke")
h = isempty(ARGS) ? 5. : 3.
reps = isempty(ARGS) ? 9 : 1
lead = GapConstraint(LonActor(13,5);gap=2,headway=.75)
rear = GapConstraint(LonActor(-12,6);side=:rear,gap=2,headway=.75)
println("Julia=$VERSION threads=$(Threads.nthreads()) horizon=$h reps=$reps lookahead=8")
compare(GoalHorizon,(),:horizon,6h,h,reps)
compare(GoalDistance,(),:distance,6h,h,reps)
compare(GoalExact,(),:exact,6h,h,reps)
compare(GoalExact,(lead,rear),:traffic,6h,h,reps)
compare(GoalDistance,(),:unreachable,15h,h,reps)
