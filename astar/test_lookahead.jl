using Test
using .JuliaFunAStar

@testset "Cost lookahead keeps goal semantics and admits earlier proofs" begin
    lim = SearchLimits(t_step=1.,t_max=1.,s_max=20.,v_max=3.,v_cruise=2.,
                       a_min=-1.,a_max=1.,a_num=3,s_step=10.,v_step=10.,a_step=10.)
    x,goal = Node(0,0,0,0,0),Node(1,.5,1,1,1)
    opts = (;lim,goal_mode=GoalDistance,max_expansions=1,optimal=true)
    @test search_path(x,goal;opts...).termination === :budget
    guided = search_path(x,goal;opts...,lookahead=1)
    @test guided.found && guided.path == [x,goal] && guided.expanded == 1
    @test guided.g_cost == search_path(x,goal;lim,goal_mode=GoalDistance,optimal=true).g_cost
    # A lattice match for GoalExact is intentionally different from
    # reaching goal.s. The cheaper stationary successor is in the same bin.
    exact = search_path(x,goal;lim,goal_mode=GoalExact,optimal=true,lookahead=1)
    @test exact.found && last(exact.path).s == 0
    @test exact.g_cost == 2
    impossible = Node(1,nextfloat(.5),1,1,1)
    no_edges(a,b) = error("reachability alone rules this out")
    dead = search_path(x,impossible;opts...,lookahead=1,edge_feasible=no_edges)
    @test dead.termination === :exhausted && dead.expanded == 0 && !dead.found
    @test search_path(x,impossible;opts...,lookahead=1,feasible=n->false).termination === :rejected_start
    @test search_path(x,x;opts...,lookahead=1,edge_feasible=no_edges).path == [x]
    @test search_path(x,Node(1,NaN,0,0,0);opts...,lookahead=2).termination === :exhausted
    @test_throws ArgumentError search_path(x,goal;lim,lookahead=1)
    for depth in (-1,true,big(typemax(Int))+1)
        @test_throws ArgumentError search_path(x,goal;opts...,lookahead=depth)
    end
    @test_throws ArgumentError search_path(x,goal;lim=SearchLimits(t_weight=-1),
                                           optimal=true,lookahead=1)
end

@testset "Travel within overlapping position envelopes" begin
    # With |v₀|=12 and |a|≤2 the car must move at least 32 m in four
    # seconds. The position intervals already overlap after three steps.
    for direction in (-1., 1.)
        lim = SearchLimits(t_step=.5,t_max=4.,s_min=-100.,s_max=100.,
                           v_min=-20.,v_max=20.,v_cruise=12.,a_min=-2.,a_max=2.,
                           a_num=3,t_weight=0.)
        start = Node(0,0,12direction,0,0)
        goal = Node(4,32direction,4direction,0,0)
        lower = JuliaFunAStar._lookahead_priority(start,goal,lim,GoalHorizon,0.,0.,8)
        @test 32 - 1e-12 <= lower <= 32
        exact = search_path(start,goal;lim,optimal=true)
        guided = search_path(start,goal;lim,optimal=true,lookahead=8)
        @test exact.found && guided.found
        @test lower <= guided.g_cost == exact.g_cost
    end

    # A positive speed need not produce a representable displacement.
    # At this scale the additions of both 1 and ±0.125 round away.
    x = Node(0.,1e16,1.,0.,0.)
    goal = Node(4.,1e16,1.,0.,0.)
    lim = SearchLimits(t_step=1.,t_max=4.,s_min=1e16-32.,s_max=1e16+32.,
                       v_max=3.,v_cruise=1.,a_min=-.25,a_max=.25,a_num=3,t_weight=0.)
    @test JuliaFunAStar._lookahead_priority(x,goal,lim,GoalHorizon,0.,0.,4) == 0.
    @test search_path(x,goal;lim,optimal=true,lookahead=4).g_cost == 0.

    # The optimistic upper endpoint overflows in layer two. The legal
    # zero-acceleration branch still moves one metre per second.
    lim = SearchLimits(t_step=1.,t_max=2.,v_max=1e308,v_cruise=1.,
                       a_min=-1e308,a_max=1e308,a_num=3)
    x,goal = Node(0,0,1,0,0), Node(2,2,1,0,0)
    @test search_path(x,goal;lim,optimal=true,lookahead=2).g_cost == 6.
end

@testset "Guided path cost, traffic and nonbinary clocks" begin
    for mode in (GoalHorizon,GoalDistance,GoalExact), depth in (1,2,8)
        step = .3
        start = Node(.15,1.,3.,0.,0.)
        t = start.t
        for _ in 1:5
            t += step
        end
        lim = SearchLimits(t_step=step,t_max=t,v_max=8.,v_cruise=4.,
                           s_max=15.,a_min=-2.,a_max=2.,a_num=5,s_step=.25,
                           heuristic_alpha=1e60,j_min=-5.,j_max=5.)
        goal = Node(t,5.5,3.,0.,0.)
        traffic = (GapConstraint(LonActor(5,3);gap=1,headway=.5),
                   GapConstraint(LonActor(-3,3);side=:rear,gap=1,headway=.5))
        opts = (;lim,goal_mode=mode,optimal=true,t_tol=0.,traffic,
                feasible=n->n.v<=4.5,edge_feasible=(a,b)->abs(b.a-a.a)<=1.)
        plain = search_path(start,goal;opts...)
        guided = search_path(start,goal;opts...,lookahead=depth)
        @test guided.found && plain.found
        @test guided.g_cost == plain.g_cost == path_edge_cost_sum(guided.path,lim)
        @test reach_goal(last(guided.path),goal,lim;mode,t_tol=0.)
        @test path_kinematics_consistent(guided.path,lim)
        @test all(rule->path_clearance(guided.path,rule).feasible,traffic)
    end
    # Neither nonzero start times nor a goal reached before the time
    # layer may be excluded by a projection that counts only time.
    start,goal = Node(.125,0.,4.,0.,0.), Node(8.,20.,4.,0.,0.)
    lim = SearchLimits(t_step=.5,t_max=7.,s_max=1.,v_max=8.,v_cruise=4.,
                       a_min=-1.,a_max=1.,a_num=3)
    r = search_path(start,goal;lim,optimal=true,lookahead=32,t_tol=0.)
    @test r.found && last(r.path).t == .625 && last(r.path).s >= lim.s_max
    @test r.g_cost == search_path(start,goal;lim,optimal=true,t_tol=0.).g_cost
end

@testset "Lookahead respects floating-point displacements and unbounded bins" begin
    # A unit motion can round away at a large common world offset.
    x = Node(0.,1e16,1.,0.,0.)
    goal = Node(2.,1e16,1.,0.,0.)
    lim = SearchLimits(t_step=1.,t_max=2.,s_max=1e16+32.,s_min=1e16-32.,
                       v_max=2.,v_cruise=1.,a_min=-1.,a_max=1.,a_num=3)
    for mode in (GoalHorizon,GoalExact)
        opts = (;lim,goal_mode=mode,optimal=true)
        @test search_path(x,goal;opts...,lookahead=2).g_cost == search_path(x,goal;opts...).g_cost
    end
    # The upper bound may lie beyond Int bins while every legal speed
    # remains small. No conversion of that optimistic endpoint is needed.
    lim = SearchLimits(t_step=1.,t_max=2.,s_max=10.,v_max=3.,v_cruise=1.,
                       a_min=-1e100,a_max=1e100,a_num=3)
    x,goal = Node(0,0,1,0,0),Node(2,2,1,0,0)
    r = search_path(x,goal;lim,goal_mode=GoalExact,optimal=true,lookahead=8)
    @test r.found && last(r.path).s == 2.
    @test r.g_cost == path_edge_cost_sum(r.path,lim)

    setprecision(BigFloat,128) do
        lim = SearchLimits(t_step=big"0.5",t_max=big"1.5",v_max=5.,v_cruise=2.,
                           a_min=-1.,a_max=1.,a_num=3,s_weight=0.,t_weight=0.)
        x,goal = Node(0,0,2,0,0),Node(1.5,3,2,0,0)
        r = search_path(x,goal;lim,optimal=true,lookahead=8)
        @test r.found && r.g_cost == 0 && r.g_cost isa BigFloat
    end
end
