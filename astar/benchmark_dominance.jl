# Run with julia --startup-file=no --project=astar astar/benchmark_dominance.jl
# The always-accepting edge predicate retains the five-coordinate key but
# changes no feasible transitions. Julia can inline and eliminate its body.
using Statistics: median
include("astar_final.jl")
using .JuliaFunAStar

function compare_keys(mode, depth, traffic=())
    lim = SearchLimits(t_step=.5,t_max=5.,s_step=.25,v_step=.5,a_step=.5,
                       v_max=12.,v_cruise=6.,s_max=80.,a_min=-2.,a_max=2.,a_num=5,
                       j_min=-6.,j_max=6.)
    start, goal = Node(0,0,6,0,0), Node(5,30,6,0,0)
    opts = (;lim,traffic,goal_mode=mode,optimal=true,lookahead=depth)
    full() = search_path(start,goal;opts...,edge_feasible=(x,y)->true)
    compact() = search_path(start,goal;opts...)
    a, b = full(), compact()
    @assert a.found && b.found && a.g_cost == b.g_cost
    for result in (a,b)
        @assert result.g_cost == path_edge_cost_sum(result.path,lim)
        @assert path_kinematics_consistent(result.path,lim)
        @assert all(rule->path_clearance(result.path,rule).feasible,traffic)
    end

    times = (Float64[],Float64[])
    for i in 1:9
        for j in (isodd(i) ? (1,2) : (2,1))
            elapsed = @elapsed result = j == 1 ? full() : compact()
            @assert result.g_cost == a.g_cost
            push!(times[j],elapsed*1000)
        end
    end
    println("mode=$mode traffic=$(length(traffic)) lookahead=$depth cost=$(a.g_cost)",
            " expanded=$((a.expanded,b.expanded)) generated=$((a.generated,b.generated))",
            " bytes=$(((@allocated full()),(@allocated compact()))) median_ms=$(median.(times))")
end

println("Julia=$VERSION threads=$(Threads.nthreads()) order=(full,compact)")
traffic = (GapConstraint(LonActor(13,5);gap=2,headway=.75),
           GapConstraint(LonActor(-12,6);side=:rear,gap=2,headway=.75))
for depth in (0,8)
    compare_keys(GoalHorizon,depth)
    compare_keys(GoalDistance,depth)
    compare_keys(GoalExact,depth)
    compare_keys(GoalExact,depth,traffic)
end
