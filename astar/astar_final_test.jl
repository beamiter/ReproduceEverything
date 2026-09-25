include(joinpath(@__DIR__, "astar_final.jl"))
using .JuliaFunAStar
using Test

@testset "SearchLimits contract" begin
    lim = SearchLimits()
    @test lim.a_num == 21
    @test_throws ArgumentError SearchLimits(a_num=1)
    @test_throws ArgumentError SearchLimits(t_step=-0.1)
    @test_throws ArgumentError SearchLimits(v_max=1.0, v_min=2.0)
    @test_throws ArgumentError SearchLimits(v_cruise=100.0)
end

@testset "Node lattice equality" begin
    lim = SearchLimits()
    a = Node(0.0, 0.0, 12.0, 0.0, 0.0)
    b = Node(0.0, 0.0, 12.0, 1.0, 0.0)  # different accel → different bins
    @test quantize(a, lim) != quantize(b, lim)
    @test a != b
    # Continuous equality must not collapse via hash alone (notebook bug).
    c = Node(0.0, 0.0, 12.0, 0.0, 0.0)
    @test a == c
    @test hash(a) == hash(c)
end

@testset "Neighbors respect jerk / velocity box" begin
    lim = SearchLimits(a_num=5)
    n0 = Node(0.0, 0.0, 12.0, 0.0, 0.0)
    ns = neighbor_nodes(n0, lim)
    @test !isempty(ns)
    for n in ns
        @test lim.v_min <= n.v <= lim.v_max
        @test lim.j_min <= n.j <= lim.j_max
        @test n.t ≈ lim.t_step
    end
    # Hard jerk wall: large accel jump from a_max should be filtered.
    hot = Node(0.0, 0.0, 12.0, lim.a_max, 0.0)
    cold_neighbors = neighbor_nodes(hot, SearchLimits(a_num=3, j_max=0.5, j_min=-0.5))
    for n in cold_neighbors
        @test abs(n.j) <= 0.5 + 1e-12
    end
end

@testset "Search finds a finite rest-biased cruise path" begin
    lim = SearchLimits(t_max=5.0, s_max=80.0, a_num=11)
    start = Node(0.0, 0.0, 12.2148, 0.0, 0.0)
    goal = Node(5.0, 17.6424, 0.0, 0.0, 0.0)
    result = search_path(start, goal; lim=lim, max_expansions=50_000)
    @test result.found
    @test !isempty(result.path)
    @test result.path[1].t == 0
    @test result.path[end].t <= lim.t_max + 1e-9
    # Monotone time.
    ts = [n.t for n in result.path]
    @test issorted(ts)
    # Kinematic consistency of consecutive samples.
    for i in 1:(length(result.path) - 1)
        a, b = result.path[i], result.path[i + 1]
        @test b.t ≈ a.t + lim.t_step atol=1e-9
    end
    @test isfinite(result.g_cost)
    @test result.expanded > 0
    series = path_timeseries(result.path)
    @test length(series.t) == length(result.path)
    @test series.t == ts
    @test isempty(path_timeseries(Node{Float64}[]).t)
end

@testset "GoalMode variants" begin
    lim = SearchLimits(t_max=2.0, s_max=100.0, a_num=5)
    n = Node(2.0, 1.0, 5.0, 0.0, 0.0)
    g = Node(2.0, 10.0, 5.0, 0.0, 0.0)
    @test reach_goal(n, g, lim; mode=GoalHorizon)
    @test !reach_goal(n, g, lim; mode=GoalDistance)
    @test reach_goal(Node(0.0, 10.0, 0.0, 0.0, 0.0), g, lim; mode=GoalDistance)
    @test reach_goal(g, g, lim; mode=GoalExact)
    @test !reach_goal(n, g, lim; mode=GoalExact)
end

@testset "Budget and empty open-set failure modes" begin
    lim = SearchLimits(t_max=0.25, s_max=1e6, v_max=0.1, v_min=0.0, v_cruise=0.05, a_num=3)
    start = Node(0.0, 0.0, 0.05, 0.0, 0.0)
    goal = Node(5.0, 100.0, 0.0, 0.0, 0.0)
    tiny = search_path(start, goal; lim=lim, max_expansions=1)
    @test tiny.expanded <= 1
    # Impossible: already past t_max with nowhere to go.
    stuck = search_path(Node(5.0, 0.0, 0.0, 0.0, 0.0), goal;
                        lim=SearchLimits(t_max=1.0, s_max=1e9), max_expansions=10)
    # At t=t_max the goal test may fire; if not, search must terminate cleanly.
    @test stuck.found || isempty(stuck.path)
end

println("astar_final_test: all passed")
