# julia --startup-file=no --threads=1 --project=astar astar/benchmark_workspace.jl
using Statistics: median
include("astar_final.jl")
using .JuliaFunAStar

function compare_workspace(label; optimal=false, lookahead=0, traffic=(), edge_feasible=nothing)
    lim = SearchLimits(t_step=.5,t_max=5.,s_step=.25,v_step=.5,a_step=.5,
                       v_max=12.,v_cruise=6.,s_max=80.,a_min=-2.,a_max=2.,a_num=5,
                       j_min=-6.,j_max=6.)
    options = (;lim,goal_mode=GoalExact,optimal,lookahead,traffic,edge_feasible)
    # Vary the initial position and speed across calls. Each target is
    # reachable by maintaining speed throughout the five-second horizon.
    queries = [(Node(0,s,v,0,0),Node(5,s+5v,v,0,0)) for (s,v) in
               ((0.,6.), (.5,5.5), (1.,6.25), (1.5,5.75))]
    workspace = SearchWorkspace()
    batch(ws) = [search_path(start,goal; options..., workspace=ws) for (start,goal) in queries]
    reference = batch(nothing)
    for result in reference
        @assert result.found && result.g_cost == path_edge_cost_sum(result.path,lim)
        @assert path_kinematics_consistent(result.path,lim)
        @assert all(rule->path_clearance(result.path,rule).feasible,traffic)
    end
    function check(results)
        for (a,b) in zip(reference,results)
            @assert b.found && isequal(a.path,b.path) && isequal(a.g_cost,b.g_cost)
            @assert (a.termination,a.expanded,a.generated) == (b.termination,b.expanded,b.generated)
        end
    end
    check(batch(workspace))
    times = (Float64[],Float64[])
    bytes = (Int[],Int[])
    for i in 1:9
        for j in (isodd(i) ? (1,2) : (2,1))
            trial = @timed (j == 1 ? batch(nothing) : batch(workspace))
            check(trial.value)
            push!(times[j], trial.time*1000)
            push!(bytes[j], trial.bytes)
        end
    end
    println(label, " expanded=",sum(r->r.expanded,reference),
            " bytes=",round.(Int,median.(bytes)), " median_ms=",median.(times))
end

println("Julia=$VERSION threads=$(Threads.nthreads()) queries=4 order=(fresh,reused)")
traffic = (GapConstraint(LonActor(14,5);gap=2,headway=.75),
           GapConstraint(LonActor(-12,6);side=:rear,gap=2,headway=.75))
compare_workspace("weighted")
compare_workspace("optimal"; optimal=true)
compare_workspace("guided"; optimal=true, lookahead=8)
compare_workspace("guided + traffic + edge"; optimal=true, lookahead=8, traffic,
                  edge_feasible=(from,to)->from.j*to.j >= -4)
