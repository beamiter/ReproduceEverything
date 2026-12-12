using Test
using .JuliaFunAStar

@testset "Continuous front and rear traffic clearance" begin
    # Both endpoints have positive clearance but the actor changes order twice.
    rear = GapConstraint(LonActor(-0.2, 1); side=:rear, gap=0)
    front = GapConstraint(LonActor(0.2, 0, 2); gap=0)
    for (x, y, c) in ((Node(0,0,0,0,0), Node(1,1,2,2,2), rear),
                      (Node(0,0,1,0,0), Node(1,1,1,0,0), front))
        for node in (x, y)
            at = @inferred path_clearance([node], c)
            @test at.edge == 0 && at.time == node.t && at.source === :start
            @test at.feasible && at.margin ≈ 0.2
        end
        r = @inferred edge_clearance(x, y, c)
        @test r.margin ≈ -0.05
        @test r.time == 0.5 && r.source === :interior && !r.feasible
        @test (@inferred path_clearance([x,y], c)) == (; r..., edge=1)
        tolerant = GapConstraint(c.actor; side=c.side, gap=0, atol=0.06)
        @test edge_clearance(x,y,tolerant).feasible
    end

    # Motion starts at t=2. The front actor is stationary relative to
    # the ego at u=0. Increasing ego speed moves the critical point to u=1/2.
    x, y = Node(2,0,1,0,0), Node(3,1.5,2,1,1)
    actor = LonActor(5,-3,2)  # s(2)=3, v(2)=1
    @test edge_clearance(x,y,GapConstraint(actor;gap=0)).time == 2.
    c = GapConstraint(actor; gap=2.5, headway=0.5, atol=0)
    @test edge_clearance(x,y,c) == (margin=-0.125,time=2.5,source=:interior,feasible=false)
    rear = GapConstraint(LonActor(-3,1,1); side=:rear, gap=2.5, headway=0.5)
    @test edge_clearance(Node(0,0,1,0,0), Node(1,2,3,2,2), rear) ==
          (margin=-0.125,time=0.5,source=:interior,feasible=false)

    # As the follower reverses, the speed component saturates at zero.
    x, y = Node(0,0,-2,0,0), Node(2,0,2,2,2)
    @test edge_clearance(x,y,GapConstraint(LonActor(2,0);gap=2,headway=0.5)).margin == -1
    neg = GapConstraint(LonActor(-2,-2);side=:rear,gap=2.5,headway=5)
    @test path_clearance([x],neg).margin == -0.5
    @test path_clearance([x],GapConstraint(LonActor(1,0);gap=2,headway=3)).margin == -1

    # The stored endpoint must not hide a worse integrated endpoint or vice versa.
    x = Node(0,0,1,0,0)
    c = GapConstraint(LonActor(4,0);gap=2,headway=1)
    @test edge_clearance(x, Node(1,0,0,1,0), c) ==
          (margin=-1.5,time=1.,source=:integrated_end,feasible=false)
    @test edge_clearance(x, Node(1,0,5,0,0), c).source === :stored_end
    @test edge_clearance(x, Node(0,0,5,0,0), c).margin == -3
    p = [x,Node(1,1,1,0,0),Node(2,2,1,0,0),Node(3,1,-3,-4,-4)]
    @test path_clearance(p,c) == (margin=-1.,time=2.,source=:stored_end,feasible=false,edge=2)
    @test path_clearance(view(p,1:3), c) == path_clearance(p,c)
end

@testset "Clearance precision, scale and arguments" begin
    x = Node(1.,1e16,0.,0.,0.)
    y = Node(2.,1e16,0.,0.,0.)
    @test edge_clearance(x,y,GapConstraint(LonActor(1e16,.5);gap=.25)).margin == .25
    @test edge_clearance(x,y,GapConstraint(LonActor(1e16,-.5);side=:rear,gap=.25)).margin == .25
    low = Node(1.,0.,0.,0.,0.)
    @test path_clearance([low],GapConstraint(LonActor(1e16,.5);gap=1e16)).margin == .5
    @test path_clearance([low],GapConstraint(LonActor(-1e16,.5);side=:rear,gap=1e16)).margin == -.5
    t = 2.0^500
    actor = LonActor(2.0^1000,-2t,2.)
    r = edge_clearance(Node(0.,-.25,0.,0.,0.),Node(2t,-.25,0.,0.,0.),
                       GapConstraint(actor;gap=.5))
    @test r == (margin=-.25,time=t,source=:interior,feasible=false)
    @test edge_clearance(Node(0.,-.25,0.,0.,0.),Node(2t,-.25,0.,0.,0.),
                        GapConstraint(actor;gap=.25,atol=0)).feasible
    @test path_clearance([Node(2.,-1e308,0.,0.,0.)],
                         GapConstraint(LonActor(1e308,-1e308);gap=0)).margin == 0
    # Different minima can round to the same value even when their times
    # differ by a whole step. Check both the edge and path tie breakers.
    far = GapConstraint(LonActor(2.0^55,0);gap=0)
    straight = [Node(i,i,1,0,0) for i in 0:2]
    @test edge_clearance(straight[1],straight[2],far).time == 1.
    @test path_clearance(straight,far).time == 2.
    @test path_clearance(straight,far).edge == 2
    flat = GapConstraint(LonActor(2.0^55,1);gap=0)
    @test path_clearance(straight,flat).time == 0.
    @test path_clearance(straight,flat).edge == 1
    # A product can round to signed zero. Its sign still matters at atol=0.
    tiny = GapConstraint(LonActor(0.,-1e-200);gap=0,atol=0)
    brief = [Node(i*1e-200,0.,0.,0.,0.) for i in 0:2]
    @test !path_clearance(brief,tiny).feasible
    @test path_clearance(brief,tiny).time == 2e-200
    @test !path_clearance(brief[2:2],tiny).feasible
    @test !JuliaFunAStar._traffic_feasible((tiny,),brief[1],brief[2])
    c = GapConstraint(LonActor(0,0);gap=0)
    @test edge_clearance(x,y,GapConstraint(LonActor(1,0);gap=big"0.1")).margin isa BigFloat
    for bad in (-1.,NaN,Inf,-Inf)
        @test_throws ArgumentError GapConstraint(c.actor;gap=bad)
        @test_throws ArgumentError GapConstraint(c.actor;gap=1,headway=bad)
        @test_throws ArgumentError GapConstraint(c.actor;gap=1,atol=bad)
    end
    @test_throws ArgumentError GapConstraint(c.actor;side=:both,gap=0)
    @test_throws ArgumentError path_clearance(Node{Float64}[],c)
    @test_throws ArgumentError path_clearance([y,x],c)
    @test_throws ArgumentError path_clearance([Node(1,0,NaN,0,0)],c)
    @test_throws ArgumentError edge_clearance(x,Node(2,0,0,Inf,0),c)
    @test_throws ArgumentError path_clearance([Node(0,-1e308,0,0,0)],
                                               GapConstraint(LonActor(1e308,0);gap=0))
    @test_throws ArgumentError search_path(x,y;traffic=(c,nothing))
    @test_throws ArgumentError search_path(x,y;traffic=c.actor)
end

@testset "Traffic checks compose with search predicates and goal modes" begin
    lim = SearchLimits(t_step=1.,t_max=1.,a_min=-2.,a_max=2.,a_num=3,
                       v_max=6.,v_cruise=2.,s_max=20.)
    x, y = Node(0,0,0,0,0), Node(1,1,2,2,2)
    rear = GapConstraint(LonActor(-0.2,1);side=:rear,gap=0)
    for optimal in (false,true)
        opts = (;lim,optimal,goal_mode=GoalExact)
        @test search_path(x,y;opts...,feasible=n->ahead_gap_ok(n,rear.actor;gap=0)).found
        @test search_path(x,y;opts...,traffic=rear).termination === :exhausted
        @test search_path(x,x;opts...,traffic=rear).termination === :goal
        @test search_path(x,x;opts...,traffic=GapConstraint(rear.actor;gap=0)).termination === :rejected_start
        @test search_path(x,x;opts...,traffic=rear,feasible=n->false).termination === :rejected_start

        start, goal = Node(0,0,2,0,0), Node(1,2,2,0,0)
        front = GapConstraint(LonActor(3,2); gap=2,headway=.5)
        back = GapConstraint(LonActor(-3,2); side=:rear,gap=2,headway=.5)
        for traffic in ((front,back), [front,back])
            result = search_path(start,goal;lim,optimal,traffic)
            @test result.found && result.path==[start,goal]
            @test all(c->path_clearance(result.path,c).feasible,traffic)
            @test path_kinematics_consistent(result.path,lim)
            @test result.g_cost ≈ path_edge_cost_sum(result.path,lim)
            @test !search_path(start,goal;lim,optimal,traffic,edge_feasible=(a,b)->b.a!=0).found
            @test !search_path(start,goal;lim,optimal,traffic,feasible=n->n.t==0 || n.a!=0).found
        end
        @test search_path(start,goal;lim,optimal,traffic=nothing).path ==
              search_path(start,goal;lim,optimal,traffic=()).path
    end
end
