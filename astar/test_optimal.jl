using Test
using .JuliaFunAStar

@testset "Node keys follow floating-point dictionary equality" begin
    p = Node(0., 0., 1., 0., 0.)
    m = Node(0., 0., 1., 0., -0.)
    @test p == m
    @test !isequal(p, m)
    nodes = Dict(p => :positive, m => :negative)
    @test length(nodes) == 2
    @test nodes[p] == :positive && nodes[m] == :negative

    f = Node(0f0, 0f0, 1f0, 0f0, 0f0)
    @test isequal(p, f)
    @test hash(p) == hash(f)
    @test nodes[f] == :positive

    a = Node(0., 0., NaN, 0., 0.)
    b = Node(0., 0., -NaN, 0., 0.)
    @test a != b
    @test isequal(a, b)
    @test hash(a) == hash(b)
    @test haskey(Dict(a => 1), b)
end

@testset "Uniform cost search retains continuous states and cost ordering" begin
    start = Node(0,0,0,0,0)
    goal = Node(1,0.5,1,1,1)
    lim = SearchLimits(t_step=1.,t_max=1.,s_max=20.,v_max=3.,v_cruise=2.,
                       a_min=-1.,a_max=1.,a_num=3,s_step=10.,v_step=10.,a_step=10.)
    # The idle and moving successors share a lattice bin. The cheaper
    # idle representative cannot reach the distance goal in this horizon.
    @test !search_path(start,goal;lim,goal_mode=GoalDistance).found
    moving = search_path(start,goal;lim,goal_mode=GoalDistance,optimal=true)
    @test moving.found && moving.path==[start,goal]
    @test moving.g_cost ≈ 2.9
    @test moving.g_cost ≈ path_edge_cost_sum(moving.path,lim)
    @test path_kinematics_consistent(moving.path,lim)
    @test !search_path(start,goal;lim,goal_mode=GoalDistance,optimal=true,max_expansions=1).found
    @test search_path(start,start;lim,goal_mode=GoalExact,optimal=true,max_expansions=1).expanded==0
    @test !search_path(start,goal;lim,optimal=true,feasible=n->false).found

    start = Node(0,0,5,0,0)
    goal = Node(2,10,5,0,0)
    for alpha in (0.,1.05,100.)
        lim = SearchLimits(t_step=1.,t_max=2.,s_max=100.,v_max=10.,v_cruise=5.,
                           a_min=-1.,a_max=1.,a_num=3,heuristic_alpha=alpha)
        if alpha==1.05
            @test search_path(start,goal;lim).g_cost==14.
        end
        exact = search_path(start,goal;lim,goal_mode=GoalHorizon,optimal=true,t_tol=0.)
        @test exact.found && exact.g_cost ≈ 12.5
        @test last(exact.path).s==8 && last(exact.path).t==2
        @test exact.g_cost ≈ path_edge_cost_sum(exact.path,lim)
        @test reach_goal(last(exact.path),goal,lim;t_tol=0.)
    end
    for kw in ((s_weight=-1.,),(t_weight=-1.,))
        @test_throws ArgumentError search_path(start,goal;lim=SearchLimits(;kw...),optimal=true)
    end
    @test_throws ArgumentError search_path(start,Node(NaN,0,0,0,0);goal_mode=GoalExact)
    @test_throws ArgumentError search_path(start,goal;t_tol=Inf)
    @test_throws ArgumentError search_path(start,goal;t_tol=-0.1)
end

@testset "Optimal search keeps incoming jerk visible to edge predicates" begin
    # After accelerations (1,-2,1,0), the position, speed and acceleration
    # equal those of (0,0,0,0). Only the incoming jerk differs.
    lim = SearchLimits(t_step=1.,t_max=5.,s_max=100.,v_max=12.,v_cruise=4.,
                       a_min=-2.,a_max=2.,a_num=5,j_min=-4.,j_max=4.)
    start = Node(0,0,4,0,0)
    goal = Node(5,20,4,0,0)
    allowed(n) = n.t!=4 || (n.s==16 && n.v==4 && n.a==0)
    edge(a,b) = a.t!=4 || a.j == -1
    result = search_path(start,goal;lim,feasible=allowed,edge_feasible=edge,optimal=true)
    @test result.found
    @test result.path[end-1].j == -1
    @test all(allowed,result.path)
    @test all(edge(u,v) for (u,v) in zip(result.path,result.path[2:end]))
    @test result.g_cost ≈ path_edge_cost_sum(result.path,lim)
    @test path_time_consistent(result.path,lim)
    @test path_kinematics_consistent(result.path,lim)
    @test path_within_limits(result.path,lim)
end

@testset "Explicit search termination and representable transitions" begin
    start = Node(0,0,2,0,0)
    goal = Node(3,100,2,0,0)
    lim = SearchLimits(t_step=1.,t_max=3.,v_max=6.,v_cruise=2.,a_min=-1.,a_max=1.,a_num=3)
    for optimal in (false,true)
        @test search_path(start,goal;lim,optimal).termination==:goal
        @test search_path(start,goal;lim,optimal,max_expansions=1).termination==:budget
        @test search_path(start,goal;lim,optimal,goal_mode=GoalDistance).termination==:exhausted
        @test search_path(start,goal;lim,optimal,feasible=n->false).termination==:rejected_start
        @test search_path(Node(0,0,Inf,0,0),goal;lim,optimal).termination==:invalid_start
        # Empty frontier exactly on the budget is exhaustion, not truncation.
        @test search_path(start,goal;lim,optimal,max_expansions=1,
                          edge_feasible=(u,v)->false).termination==:exhausted
    end
    @test SearchResult([start],0.,0,1,true).termination==:goal
    @test SearchResult{Float64}(Node{Float64}[],Inf,1,1,false).termination==:unknown
    @test isempty(neighbor_nodes(Node(1e18,0.,1.,0.,0.), SearchLimits(t_max=2e18)))
    @test isempty(neighbor_nodes(Node(0.,1.7e308,1e308,0.,0.),
        SearchLimits(v_max=1.1e308,t_step=1.,a_num=3,a_min=-1.,a_max=1.)))
    huge = SearchLimits(t_weight=floatmax(Float64),t_step=2.,t_max=4.)
    @test_throws OverflowError search_path(start,goal;lim=huge,optimal=true)
end

# Short-horizon oracle with integer arithmetic and no state merging.
# Each step lasts one second. Positions are in half-metres, costs in
# twentieths. Nonnegative speed makes the end the closest point to a
# stationary lead vehicle. GoalExact bins are narrower than the grid.
function enumerate_prefix_cost(mode, target, front, require_jerk, t=0, s=0, v=3, a=0, cost=0)
    terminal = mode == GoalHorizon ? t == 6 || s >= 30 :
               mode == GoalDistance ? s >= target :
               t == 6 && s == target && v == 3 && a == 0
    terminal && return cost
    best = typemax(Int)
    t == 6 && return best
    for b in -2:2
        w = v + b
        0 <= w <= 6 || continue
        next_s = s + v + w
        front && next_s > 33 && continue
        j = b - a
        require_jerk && t == 3 && j != -1 && continue
        stage = 40 + 10*(v+w) + abs(b) + (a*b < 0 ? 60 : 0)*abs(j) + 15*abs(j)
        candidate = enumerate_prefix_cost(mode,target,front,require_jerk,t+1,next_s,w,b,cost+stage)
        best = min(best,candidate)
    end
    return best
end

@testset "Cheapest prefixes with equal kinematics and distinct incoming jerks" begin
    start = Node(0,0,3,0,0)
    lim = SearchLimits(t_step=1.,t_max=6.,s_max=15.,v_max=6.,v_cruise=3.,
                       a_min=-2.,a_max=2.,a_num=5,j_min=-4.,j_max=4.)
    lead = GapConstraint(LonActor(17.5,0);gap=1)
    for mode in (GoalDistance,GoalExact,GoalHorizon), target in (26,33,36),
        front in (true,false), require_jerk in (true,false)
        goal = Node(6,target/2,3,0,0)
        expected = enumerate_prefix_cost(mode,target,front,require_jerk)
        feasible(n) = !require_jerk || n.t != 4 || n.j == -1
        traffic = front ? (lead,) : ()
        for lookahead in (0,8)
            opts = (;lim,goal_mode=mode,optimal=true,lookahead,feasible,traffic)
            compact = search_path(start,goal;opts...)
            full = search_path(start,goal;opts...,edge_feasible=(x,y)->true)
            @test compact.termination == full.termination ==
                (expected == typemax(Int) ? :exhausted : :goal)
            @test compact.g_cost == full.g_cost
            compact.found || continue
            @test compact.g_cost ≈ expected/20 atol=1e-12
            @test compact.g_cost == path_edge_cost_sum(compact.path,lim)
            @test all(feasible,compact.path) && path_kinematics_consistent(compact.path,lim)
            @test !front || path_clearance(compact.path,lead).feasible
        end
    end
    # Exhausting this entire graph under the compact expansion budget
    # cannot be done if the previous jerk must be distinguished.
    goal = Node(6,100,3,0,0)
    opts = (;lim,goal_mode=GoalDistance,optimal=true)
    compact = search_path(start,goal;opts...)
    full = search_path(start,goal;opts...,edge_feasible=(x,y)->true)
    @test compact.termination == full.termination == :exhausted
    @test compact.expanded == compact.generated < full.expanded == full.generated
    cap = compact.expanded
    @test search_path(start,goal;opts...,max_expansions=cap).termination == :exhausted
    @test search_path(start,goal;opts...,max_expansions=cap,
                      edge_feasible=(x,y)->true).termination == :budget
end
