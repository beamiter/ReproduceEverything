using Test
using .JuliaFunAStar

# Keep the allocation measurement behind a function barrier with a warm call
# for each concrete workspace type, including Nothing.
function workspace_allocations(start, goal, lim, workspace)
    run() = search_path(start, goal; lim, goal_mode=GoalExact, optimal=true, workspace)
    run()
    return @allocated run()
end

@testset "Reusable search workspace" begin
    workspace = SearchWorkspace()
    start = Node(0,0,6,0,0)
    goal = Node(4,24,6,0,0)
    lim = SearchLimits(t_step=.5, t_max=4., a_min=-2., a_max=2., a_num=5)
    first_plan = search_path(start,goal; lim, workspace)
    saved = copy(first_plan.path)
    @test first_plan.found

    # Reuse the same arrays after budget cutoffs, early goals and exhaustion,
    # including mode switches that change which coordinates form a search key.
    rules = (GapConstraint(LonActor(13,5); gap=2, headway=.75),
             GapConstraint(LonActor(-12,6); side=:rear, gap=2, headway=.75))
    edge = (from,to) -> from.j * to.j >= -4
    for (optimal,lookahead,edge_feasible) in ((false,0,nothing), (true,0,nothing),
                                              (true,3,edge), (true,6,nothing),
                                              (true,0,edge), (false,0,edge)),
        (goal_mode,max_expansions) in ((GoalDistance,3), (GoalExact,100_000),
                                       (GoalHorizon,100_000))
        options = (;lim,goal_mode,max_expansions,optimal,lookahead,edge_feasible,traffic=rules)
        expected = search_path(start,goal; options...)
        actual = search_path(start,goal; options..., workspace)
        @test actual.termination == expected.termination
        @test actual.found == expected.found
        @test actual.expanded == expected.expanded
        @test actual.generated == expected.generated
        @test isequal(actual.g_cost,expected.g_cost)
        @test isequal(actual.path,expected.path)
    end

    shorter = SearchLimits(t_step=1., t_max=2., a_min=-1., a_max=1., a_num=3)
    @test search_path(start,goal; lim=shorter, workspace, goal_mode=GoalDistance).termination == :exhausted
    @test search_path(start,start; lim=shorter, workspace, goal_mode=GoalExact).path == [start]
    @test search_path(start,goal; lim, workspace, feasible=x->false).termination == :rejected_start
    @test search_path(Node(-1,0,6,0,0),goal; lim, workspace).termination == :invalid_start

    # A callback can fail after successors have already entered the heap.
    fail = n -> n.t <= .5 || error("interrupted")
    @test_throws ErrorException search_path(start,goal; lim, workspace, feasible=fail)
    nested = n -> n.t <= .5 || search_path(start,goal; lim, workspace).found
    @test_throws ArgumentError search_path(start,goal; lim, workspace, feasible=nested)
    later = search_path(start,goal; lim, workspace)
    @test later.path == saved == first_plan.path
    empty!(later.path)
    @test first_plan.path == saved
    @test search_path(start,goal; lim, workspace).path == saved

    @test_throws ArgumentError search_path(start,goal; lim, workspace=SearchWorkspace{Float32}())
    big_start = Node(0,0,6,0,0,BigFloat)
    big_plan = search_path(big_start,goal; lim=shorter, workspace=SearchWorkspace{BigFloat}())
    @test big_plan.found && big_plan isa SearchResult{BigFloat}

    fresh = workspace_allocations(start,goal,lim,nothing)
    reused = workspace_allocations(start,goal,lim,workspace)
    @test reused < fresh ÷ 4
end
