# Stress the guided search outside the short dyadic cases. Generate decimal
# steps, almost coincident bins, off-grid times, and shifted world positions.
using Random
include(joinpath(@__DIR__,"..","astar","astar_final.jl"))
using .JuliaFunAStar

function instance(rng, trial)
    dt = rand(rng,(.03,.1,.2,.333,1/3,.6,1.25))
    t0 = rand(rng, (0.,dt/2,0.371,17.5,2.0^26)) + rand(rng)*dt
    tmax = t0
    for _ in 1:rand(rng,1:6)
        tmax += dt
    end
    shift = rand(rng, (0.,-15.,20.,-2.0^40,2.0^40))
    v = rand(rng)*(trial%4==1 ? 2 : 10) - 1
    start = Node(t0, shift+5rand(rng), v, 0., 0.)
    s_max = start.s+12rand(rng)+.01
    lim = SearchLimits(t_step=dt,t_max=tmax,s_min=shift-2,s_max=s_max,
        s_step=rand(rng,(.013,.2,.9,5.,10.)),v_step=rand(rng,(.13,.71,4.5)),
        a_step=rand(rng,(.1,.35,3.,8.)),a_min=-rand(rng)*4-.2,a_max=rand(rng)*4+.2,
        v_min=-2.,v_max=12.,v_cruise=4.,a_num=rand(rng,2:5),
        j_min=-rand(rng,(.1,3.14,20.,100.)),j_max=rand(rng,(.3,6.5,40.,200.)),
        s_weight=rand(rng,(0.,1e-13,.5,1.,1e12)),t_weight=rand(rng,(0.,1e-12,1.,2.,1e13)))
    mode = (GoalDistance,GoalHorizon,GoalExact)[mod1(trial,3)]
    # Use a sampled legal path for half of the targets. The remaining
    # ones need not be reachable. Derive the mode independently of parity.
    goal = if isodd(trial)
        candidate = start
        for _ in 1:rand(rng,1:6)
            choices = neighbor_nodes(candidate,lim)
            isempty(choices) && break
            candidate = rand(rng,choices)
        end
        candidate
    else
        Node(tmax,start.s+rand(rng)*14,rand(rng)*10,randn(rng)*3,0.)
    end
    tol = rand(rng,(0.,.01dt,dt/2,1.25dt))
    return start,goal,lim,mode,tol
end

# Enumerate descendants without merging. Each finite estimate must not
# decrease on a live edge. A proved dead box may have no terminal descendant.
function check_bounds(x,goal,lim,mode,tol,cost,depth,stats)
    bound = JuliaFunAStar._lookahead_priority(x,goal,lim,mode,tol,cost,depth)
    stats[1] += 1
    if reach_goal(x,goal,lim;mode,t_tol=tol)
        @assert bound == cost
        return bound,cost
    end
    reference = Inf
    for y in neighbor_nodes(x,lim)
        child,price = check_bounds(y,goal,lim,mode,tol,cost+edge_cost(x,y,lim),depth,stats)
        if child !== nothing && bound !== nothing
            @assert bound <= child (x,y,goal,lim,cost,depth,bound,child)
            stats[2] += 1
        end
        reference = min(reference,price)
    end
    if bound === nothing
        stats[3] += 1
        @assert !isfinite(reference)
    else
        @assert cost <= bound <= reference
    end
    return bound,reference
end

function audit(n,seed)
    rng = MersenneTwister(seed)
    stats = zeros(Int,3)
    reached = regular = guided = 0
    for i in 1:n
        start,goal,lim,mode,tol = instance(rng,i)
        opts = (;lim,goal_mode=mode,t_tol=tol,optimal=true)
        depth = rand(rng,(1,2,3,4,6,8,16))
        _, reference = check_bounds(start,goal,lim,mode,tol,0.,depth,stats)
        exact = search_path(start,goal;opts...)
        fast = search_path(start,goal;opts...,lookahead=depth)
        @assert exact.g_cost == fast.g_cost == reference "sample=$i depth=$depth"
        @assert fast.found == exact.found == isfinite(reference)
        if fast.found
            @assert first(fast.path) == start
            @assert all(y in neighbor_nodes(x,lim) for (x,y) in zip(fast.path,Iterators.drop(fast.path,1)))
            @assert reach_goal(last(fast.path),goal,lim;mode,t_tol=tol)
            @assert path_edge_cost_sum(fast.path,lim)==fast.g_cost
        end
        reached += fast.found
        regular += exact.expanded
        guided += fast.expanded
    end
    println("seed=$seed n=$n reachable=$reached nodes=$(stats[1])",
            " monotone_edges=$(stats[2]) dead_boxes=$(stats[3]) uniform=$regular guided=$guided")
end
isempty(ARGS) || ARGS in (["--smoke"],["--stress"]) || error("use --smoke or --stress")
audit(ARGS==["--stress"] ? 50000 : isempty(ARGS) ? 3000 : 100,18712)
