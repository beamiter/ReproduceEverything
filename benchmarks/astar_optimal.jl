# Exhaustively enumerate short action sequences. This oracle uses no bins
# for storage and no library neighbor, cost, goal-test or queue operations.
using Random
include(joinpath(@__DIR__,"..","astar","astar_final.jl"))
using .JuliaFunAStar
include("astar_clearance.jl")

function terminal(x,goal,lim,mode)
    mode==GoalDistance && return x.s >= goal.s
    mode==GoalHorizon && return x.t==lim.t_max || x.s>=lim.s_max
    bin(n) = (round(Int,n.t/lim.t_step),round(Int,n.s/lim.s_step),
              round(Int,n.v/lim.v_step),round(Int,n.a/lim.a_step))
    return bin(x)==bin(goal)
end

function action_cost(x,y,lim)
    a = abs(y.a)/max(abs(lim.a_min),abs(lim.a_max))
    j = abs(y.j)/max(abs(lim.j_min),abs(lim.j_max))
    change = x.a*y.a < 0 ? abs(y.a-x.a) : 0.
    return lim.t_weight*lim.t_step + lim.s_weight*abs(y.s-x.s) + a/10 + 3change + 3j
end

# Times and accelerations here are dyadic, including nonzero start times.
# Check possible position minima before testing the scenario predicates.
function advance(x,a,lim)
    h = lim.t_step
    j = (a-x.a)/h
    v = x.v+h*a
    lim.j_min <= j <= lim.j_max && lim.v_min <= v <= lim.v_max || return nothing
    s = x.s+(x.v+v)*h/2
    s >= lim.s_min || return nothing
    if x.v < 0 < v && x.s-x.v^2/(2a) < lim.s_min
        return nothing
    end
    return Node(x.t+h,s,v,a,j)
end

function enumerate_cost(x,goal,lim,mode,allowed,edge,cost=0.)
    terminal(x,goal,lim,mode) && return cost
    x.t>=lim.t_max && return Inf
    best = Inf
    for a in -2:2
        y = advance(x,a,lim)
        y===nothing && continue
        allowed(y) && edge(x,y) || continue
        trial = enumerate_cost(y,goal,lim,mode,allowed,edge,cost+action_cost(x,y,lim))
        best = min(best,trial)
    end
    return best
end

function verify(result,start,goal,lim,mode,allowed,edge)
    result.found || return
    path = result.path
    @assert first(path)==start && terminal(last(path),goal,lim,mode)
    cost = 0.
    for (x,y) in zip(path,@view path[2:end])
        @assert y.a in -2:2 && advance(x,y.a,lim)==y && allowed(y) && edge(x,y)
        cost += action_cost(x,y,lim)
    end
    @assert isapprox(cost,result.g_cost;atol=1e-10)
end

function audit(n,mode,seed; constrained=false)
    rng = MersenneTwister(seed)
    found = misses = higher = fast_nodes = opt_nodes = guided_nodes = 0
    for i in 1:n
        h = rand(rng,(0.5,1.))
        start = Node(rand(rng,(0.,0.125,0.25)),rand(rng,0:6),rand(rng,0:4),rand(rng,-1:1),0)
        horizon = start.t+h*rand(rng,2:6)
        limit = rand(rng,(2.,4.,8.))
        lim = SearchLimits(t_step=h,t_max=horizon,s_max=start.s+rand(rng,2:14),
            s_step=rand(rng,(0.25,1.,4.,16.)),v_step=rand(rng,(0.5,2.,8.)),
            a_step=rand(rng,(0.5,1.,8.)),v_min=rand(rng,(-2.,0.)),v_max=6.,v_cruise=3.,
            a_min=-2.,a_max=2.,a_num=5,j_min=-limit,j_max=limit,
            s_weight=rand(rng,(0.,0.5,1.)),t_weight=rand(rng,(0.,1.,2.)),
            heuristic_alpha=rand(rng,(0.,1.,1.05,4.)))
        goal = if mode==GoalExact && isodd(i)
            Node(horizon,start.s+start.v*(horizon-start.t),start.v,0,0)
        else
            Node(horizon,start.s+rand(rng,1:12),rand(rng,0:6),rand(rng,-2:2),0)
        end
        cutoff = rand(rng,(2.,4.,16.))
        allowed(x) = x.t==start.t || x.s<=start.s+10 || x.v<=4
        edge(x,y) = abs(x.j-y.j)<=cutoff
        traffic = constrained ? scenario_rules(rng,start) : ()
        permitted(x,y) = edge(x,y) && check_rules(x,y,traffic)
        reference = check_rules(start,start,traffic) ?
            enumerate_cost(start,goal,lim,mode,allowed,permitted) : Inf
        opts = (;lim,goal_mode=mode,feasible=allowed,edge_feasible=edge,traffic)
        exact = search_path(start,goal;opts...,optimal=true)
        fast = search_path(start,goal;opts...)
        guided = search_path(start,goal;opts...,optimal=true,lookahead=8)
        @assert guided.found==exact.found && guided.g_cost==exact.g_cost "mode=$mode sample=$i constrained=$constrained"
        verify(guided,start,goal,lim,mode,allowed,permitted)
        guided_nodes += guided.expanded
        @assert exact.found==isfinite(reference) "mode=$mode sample=$i reachable=$reference"
        @assert isapprox(exact.g_cost,reference;atol=1e-10) "mode=$mode sample=$i cost=$reference"
        verify(exact,start,goal,lim,mode,allowed,permitted)
        verify(fast,start,goal,lim,mode,allowed,permitted)
        found += exact.found
        misses += exact.found && !fast.found
        higher += fast.found && fast.g_cost>reference+1e-10
        opt_nodes += exact.expanded
        fast_nodes += fast.expanded
    end
    println("mode=$mode seed=$seed n=$n constrained=$constrained reachable=$found fast_misses=$misses",
            " fast_higher=$higher expanded_fast=$fast_nodes expanded_optimal=$opt_nodes expanded_guided=$guided_nodes")
end

isempty(ARGS) || ARGS in (["--smoke"],["--stress"]) || error("use --smoke or --stress")
count_per_mode = ARGS==["--stress"] ? 10000 : isempty(ARGS) ? 1000 : 50
audit_clearance(2count_per_mode,2910)
ARGS==["--stress"] && audit_scales(count_per_mode,2125)
for (i,mode) in enumerate((GoalDistance,GoalHorizon,GoalExact))
    audit(count_per_mode,mode,2890+i)
    audit(count_per_mode,mode,2900+i;constrained=true)
end
