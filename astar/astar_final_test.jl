include(joinpath(@__DIR__, "astar_final.jl"))
using .JuliaFunAStar
using Test
using Plots

const PLOT_DIR = get(ENV, "JULIAFUN_PLOT_DIR", joinpath(@__DIR__, "plots"))

# ── visual theme: night-lattice / amber + teal (match traj industrial look) ─
const C_BG    = RGB(0.07, 0.08, 0.10)
const C_PANEL = RGB(0.11, 0.12, 0.15)
const C_GRID  = RGB(0.22, 0.24, 0.28)
const C_TEXT  = RGB(0.88, 0.90, 0.92)
const C_MUTED = RGB(0.55, 0.58, 0.62)
const C_AMBER = RGB(0.95, 0.62, 0.18)
const C_TEAL  = RGB(0.20, 0.78, 0.72)
const C_ROSE  = RGB(0.92, 0.38, 0.45)
const C_LIME  = RGB(0.55, 0.85, 0.35)
const C_SKY   = RGB(0.40, 0.65, 0.95)
const C_VIOLET = RGB(0.72, 0.52, 0.95)

function apply_astar_theme!()
    default(
        background_color = C_BG,
        background_color_inside = C_PANEL,
        foreground_color = C_TEXT,
        foreground_color_grid = C_GRID,
        foreground_color_border = C_GRID,
        foreground_color_text = C_TEXT,
        foreground_color_guide = C_MUTED,
        foreground_color_title = C_TEXT,
        grid = true,
        gridalpha = 0.35,
        legendfontsize = 9,
        titlefontsize = 12,
        guidefontsize = 10,
        tickfontsize = 9,
        dpi = 140,
        fontfamily = "Computer Modern",
    )
    return nothing
end

"""Stair-step series so piecewise-constant jerk/accel reads as plateaus."""
function stair_series(t, y)
    tt = Float64[]
    yy = Float64[]
    for i in eachindex(t)
        push!(tt, t[i]); push!(yy, y[i])
        if i < length(t)
            push!(tt, t[i + 1]); push!(yy, y[i])
        end
    end
    return tt, yy
end

function assert_feasible_path(result, lim)
    @test result.found
    @test !isempty(result.path)
    @test path_within_limits(result.path, lim)
    @test path_time_consistent(result.path, lim)
    @test path_kinematics_consistent(result.path, lim)
    @test path_edge_cost_sum(result.path, lim) ≈ result.g_cost atol = 1e-8
end

function save_svaj_plot(path, result, lim; title_prefix::AbstractString)
    ts = path_timeseries(result.path)
    m = path_metrics(result.path)
    tj, jj = stair_series(ts.t, ts.j)
    ta, aa = stair_series(ts.t, ts.a)

    p_j = plot(tj, jj; fillrange = 0, fillalpha = 0.28, fillcolor = C_ROSE,
               linecolor = C_ROSE, lw = 2.2, label = "jerk", ylabel = "j [m/s^3]",
               legend = :topright,
               title = "$title_prefix  ·  cost=$(round(result.g_cost; digits=2))  exp=$(result.expanded)")
    hline!(p_j, [lim.j_max, lim.j_min]; ls = :dot, color = C_MUTED, label = false, alpha = 0.7)

    p_a = plot(ta, aa; fillrange = 0, fillalpha = 0.20, fillcolor = C_AMBER,
               linecolor = C_AMBER, lw = 2.2, label = false, ylabel = "a [m/s^2]")
    hline!(p_a, [lim.a_max, lim.a_min]; ls = :dot, color = C_MUTED, label = false, alpha = 0.7)

    p_v = plot(ts.t, ts.v; fillrange = 0, fillalpha = 0.18, fillcolor = C_TEAL,
               linecolor = C_TEAL, lw = 2.4, label = false, ylabel = "v [m/s]")
    hline!(p_v, [lim.v_cruise]; ls = :dash, color = C_LIME, label = "v_cruise", alpha = 0.85)
    hline!(p_v, [lim.v_max, lim.v_min]; ls = :dot, color = C_MUTED, label = false, alpha = 0.7)

    p_s = plot(ts.t, ts.s; linecolor = C_SKY, lw = 2.6, label = false, ylabel = "s [m]",
               xlabel = "t [s]")
    annotate!(p_s, [
        (ts.t[end], ts.s[end],
         text("ds=$(round(m.distance; digits=1))m  T=$(round(m.duration; digits=2))s",
              8, :left, C_MUTED)),
    ])

    plt = plot(p_j, p_a, p_v, p_s; layout = (4, 1), size = (960, 980),
               margin = 5Plots.mm, plot_title = "JuliaFunAStar · SVAJ")
    savefig(plt, path)
    return plt
end

function save_phase_portrait(path, result, lim; title = "s-v / v-a phase")
    ts = path_timeseries(result.path)
    p_sv = plot(ts.s, ts.v; line_z = ts.t, lw = 3.0, color = :plasma, label = "s-v",
                xlabel = "s [m]", ylabel = "v [m/s]", title = title,
                colorbar_title = "t", legend = :topright)
    hline!(p_sv, [lim.v_cruise]; ls = :dash, color = C_LIME, label = "cruise", alpha = 0.8)
    scatter!(p_sv, [ts.s[1]], [ts.v[1]]; color = C_TEAL, ms = 7, label = "start")
    scatter!(p_sv, [ts.s[end]], [ts.v[end]]; color = C_ROSE, ms = 7, markershape = :diamond,
             label = "goal")

    p_va = plot(ts.v, ts.a; line_z = ts.t, lw = 3.0, color = :inferno, label = "v-a",
                xlabel = "v [m/s]", ylabel = "a [m/s^2]", colorbar_title = "t",
                legend = :topright)
    hline!(p_va, [0.0]; ls = :dot, color = C_MUTED, label = false)
    vline!(p_va, [lim.v_cruise]; ls = :dash, color = C_LIME, label = "cruise", alpha = 0.8)
    scatter!(p_va, [ts.v[1]], [ts.a[1]]; color = C_TEAL, ms = 7, label = "start")
    scatter!(p_va, [ts.v[end]], [ts.a[end]]; color = C_ROSE, ms = 7,
             markershape = :diamond, label = "goal")

    plt = plot(p_sv, p_va; layout = (1, 2), size = (1100, 480), margin = 5Plots.mm)
    savefig(plt, path)
    return plt
end

function save_neighbor_fan(path, node, lim; title = "Acceleration lattice fan")
    ns = neighbor_nodes(node, lim)
    plt = plot(; title = title, xlabel = "dv [m/s]", ylabel = "ds [m]",
               legend = :outertopright, size = (900, 560))
    # Color by |jerk|
    for n in ns
        dv = n.v - node.v
        ds = n.s - node.s
        α = clamp(abs(n.j) / max(abs(lim.j_max), abs(lim.j_min), 1e-9), 0, 1)
        c = RGB(0.2 + 0.75α, 0.78 - 0.4α, 0.72 - 0.55α)
        plot!(plt, [0.0, dv], [0.0, ds]; color = c, lw = 1.6 + 2α, alpha = 0.75,
              arrow = true, label = false)
    end
    scatter!(plt, [0.0], [0.0]; color = C_SKY, ms = 9, label = "current")
    annotate!(plt, (0.02, 0.02,
        text("a0=$(round(node.a; digits=2))  |N|=$(length(ns))", 9, :left, C_MUTED)))
    savefig(plt, path)
    return plt
end

function save_jerk_compare(path, soft, hard, lim_soft, lim_hard; title = "Jerk envelope compare")
    ts = path_timeseries(soft.path)
    th = path_timeseries(hard.path)
    plt_v = plot(ts.t, ts.v; lw = 2.6, color = C_TEAL, label = "soft |j|<=$(lim_soft.j_max)",
                 ylabel = "v [m/s]", title = title)
    plot!(plt_v, th.t, th.v; lw = 2.4, ls = :dash, color = C_AMBER,
          label = "hard |j|<=$(lim_hard.j_max)")
    plt_j = plot(ts.t, ts.j; lw = 2.2, color = C_TEAL, label = false, ylabel = "j [m/s^3]",
                 xlabel = "t [s]")
    plot!(plt_j, th.t, th.j; lw = 2.0, ls = :dash, color = C_AMBER, label = false)
    hline!(plt_j, [lim_soft.j_max, -lim_soft.j_max]; ls = :dot, color = C_TEAL,
           alpha = 0.5, label = false)
    hline!(plt_j, [lim_hard.j_max, -lim_hard.j_max]; ls = :dot, color = C_AMBER,
           alpha = 0.5, label = false)
    plt = plot(plt_v, plt_j; layout = (2, 1), size = (960, 640), margin = 5Plots.mm)
    savefig(plt, path)
    return plt
end

function save_search_stats(path, rows; title = "Scenario search budget")
    # rows: Vector of NamedTuples (name, expanded, generated, cost, jerk_flips, accel_flips)
    names = [r.name for r in rows]
    expd = [r.expanded for r in rows]
    gen = [r.generated for r in rows]
    costs = [r.cost for r in rows]
    plt_e = bar(names, expd; color = C_TEAL, ylabel = "expanded", legend = false,
                title = title, xrotation = 20)
    plt_g = bar(names, gen; color = C_AMBER, ylabel = "generated", legend = false,
                xrotation = 20)
    plt_c = bar(names, costs; color = C_ROSE, ylabel = "g_cost", legend = false,
                xrotation = 20)
    plt = plot(plt_e, plt_g, plt_c; layout = (1, 3), size = (1100, 420),
               margin = 6Plots.mm)
    savefig(plt, path)
    return plt
end

function save_comfort_radar(path, rows; title = "Comfort proxies")
    names = [r.name for r in rows]
    n = length(names)
    x = collect(1:n)
    jf = [Float64(r.jerk_flips) for r in rows]
    af = [Float64(r.accel_flips) for r in rows]
    pj = [Float64(r.peak_j) for r in rows]
    plt = plot(; title = title, ylabel = "count / |j|", xticks = (x, names),
               xrotation = 18, size = (960, 480), legend = :topright)
    bar!(plt, x .- 0.25, jf; bar_width = 0.22, color = C_ROSE, label = "jerk flips")
    bar!(plt, x, af; bar_width = 0.22, color = C_AMBER, label = "accel flips")
    bar!(plt, x .+ 0.25, pj; bar_width = 0.22, color = C_VIOLET, label = "peak |j|")
    savefig(plt, path)
    return plt
end

function save_gallery(path; pairs)
    n = length(pairs)
    cols = min(2, n)
    rows = cld(n, cols)
    plts = Plots.Plot[]
    for (title, p) in pairs
        push!(plts, plot(p; title = title, titlefontsize = 10))
    end
    while length(plts) < rows * cols
        push!(plts, plot(; axis = false, grid = false, ticks = false,
                         background_color_inside = C_BG))
    end
    plt = plot(plts...; layout = (rows, cols), size = (1100, 360 * rows),
               plot_title = "JuliaFunAStar gallery", margin = 4Plots.mm)
    savefig(plt, path)
    return plt
end

"""s–t diagram: ego vs traffic actor, optional yield gap band / overtake mark."""
function save_traffic_st_plot(
    path, result, actor::LonActor;
    title = "Traffic s-t",
    gap = nothing,
    overtake = nothing,
    actor_label = "lead",
)
    ts = path_timeseries(result.path)
    s_other = [actor_s(actor, t) for t in ts.t]
    plt = plot(ts.t, ts.s; lw = 2.8, color = C_TEAL, label = "ego",
               xlabel = "t [s]", ylabel = "s [m]", title = title,
               legend = :outertopright, size = (960, 520))
    plot!(plt, ts.t, s_other; lw = 2.4, ls = :dash, color = C_AMBER, label = actor_label)
    if gap !== nothing
        band = s_other .- gap
        plot!(plt, ts.t, band; lw = 1.6, ls = :dot, color = C_ROSE, alpha = 0.85,
              label = "yield wall (gap=$(gap))")
        # Shade forbidden region between wall and actor.
        plot!(plt, ts.t, s_other; fillrange = band, fillalpha = 0.12,
              fillcolor = C_ROSE, linealpha = 0, label = false)
    end
    if overtake !== nothing && overtake.overtakes
        i = overtake.cross_index
        scatter!(plt, [ts.t[i]], [ts.s[i]]; color = C_LIME, ms = 8,
                 markershape = :diamond, label = "overtake")
        vline!(plt, [overtake.cross_t]; ls = :dashdot, color = C_LIME, alpha = 0.7,
               label = false)
    end
    savefig(plt, path)
    return plt
end

# ═══════════════════════════════════════════════════════════════════════════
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
    m = path_metrics(result.path)
    @test m.n == length(result.path)
    @test m.duration ≈ result.path[end].t - result.path[1].t
    @test m.distance ≈ result.path[end].s - result.path[1].s
    @test m.peak_abs_v >= maximum(abs(n.v) for n in result.path) - 1e-12
    @test m.mean_speed ≈ m.distance / m.duration
    @test m.mean_abs_j ≈ sum(abs(n.j) for n in result.path) / length(result.path)
    @test m.mean_abs_j <= m.peak_abs_j + 1e-12
    @test m.mean_abs_v ≈ sum(abs(n.v) for n in result.path) / length(result.path)
    @test m.mean_abs_a ≈ sum(abs(n.a) for n in result.path) / length(result.path)
    @test m.mean_abs_v <= m.peak_abs_v + 1e-12
    @test m.mean_abs_a <= m.peak_abs_a + 1e-12
    empty_m = path_metrics(Node{Float64}[])
    @test empty_m.n == 0 && empty_m.duration == 0 && empty_m.mean_speed == 0
    @test empty_m.mean_abs_j == 0 && empty_m.mean_abs_v == 0 && empty_m.mean_abs_a == 0
    @test path_within_limits(result.path, lim)
    @test path_time_consistent(result.path, lim)
    @test path_kinematics_consistent(result.path, lim)
    @test path_edge_cost_sum(result.path, lim) ≈ result.g_cost atol = 1e-9
    @test path_edge_cost_sum(Node{Float64}[], lim) == 0
    @test path_edge_cost_sum(result.path[1:1], lim) == 0
    @test path_jerk_sign_changes(result.path) >= 0
    @test path_jerk_sign_changes(Node{Float64}[]) == 0
    flip = [
        Node(0.0, 0.0, 1.0, 0.0, 1.0),
        Node(0.1, 0.1, 1.0, 0.0, 1.0),
        Node(0.2, 0.2, 1.0, 0.0, -1.0),
        Node(0.3, 0.3, 1.0, 0.0, 0.0),
        Node(0.4, 0.4, 1.0, 0.0, -1.0),
        Node(0.5, 0.5, 1.0, 0.0, 1.0),
    ]
    @test path_jerk_sign_changes(flip) == 2  # + → −, then − → +
    @test path_accel_sign_changes(result.path) >= 0
    @test path_accel_sign_changes(Node{Float64}[]) == 0
    aflip = [
        Node(0.0, 0.0, 1.0, 1.0, 0.0),
        Node(0.1, 0.1, 1.0, 1.0, 0.0),
        Node(0.2, 0.2, 1.0, -1.0, 0.0),
        Node(0.3, 0.3, 1.0, 0.0, 0.0),
        Node(0.4, 0.4, 1.0, -1.0, 0.0),
        Node(0.5, 0.5, 1.0, 1.0, 0.0),
    ]
    @test path_accel_sign_changes(aflip) == 2  # + → −, then − → +
    @test path_signed_jerk_impulse(result.path) ≈
          result.path[end].a - result.path[1].a atol = 1e-9
    @test path_abs_jerk_impulse(result.path) >=
          abs(path_signed_jerk_impulse(result.path)) - 1e-12
    @test path_signed_jerk_impulse(Node{Float64}[]) == 0
    @test path_abs_jerk_impulse(Node{Float64}[]) == 0
    @test path_signed_jerk_impulse(result.path[1:1]) == 0
    jerk_hand = [
        Node(0.0, 0.0, 1.0, 0.0, 0.0),
        Node(0.5, 0.0, 1.0, 0.5, 1.0),   # j=1, dt=0.5 → impulse 0.5
        Node(1.0, 0.0, 1.0, 0.0, -1.0),  # j=-1, dt=0.5 → -0.5
    ]
    @test path_signed_jerk_impulse(jerk_hand) ≈ 0.0
    @test path_abs_jerk_impulse(jerk_hand) ≈ 1.0
    @test path_rms_accel(result.path) >= 0
    @test path_rms_accel(Node{Float64}[]) == 0
    @test path_rms_accel(result.path[1:1]) == 0
    @test isfinite(path_mean_accel(result.path))
    @test path_mean_accel(Node{Float64}[]) == 0
    @test path_mean_accel(result.path[1:1]) == 0
    @test path_rms_velocity(result.path) >= 0
    @test path_rms_velocity(Node{Float64}[]) == 0
    @test path_rms_velocity(result.path[1:1]) == 0
    @test path_mean_velocity(result.path) >= 0
    @test path_mean_velocity(Node{Float64}[]) == 0
    @test path_mean_velocity(result.path[1:1]) == 0
    @test path_rms_jerk(jerk_hand) ≈ 1.0
    @test path_rms_jerk(Node{Float64}[]) == 0
    @test path_rms_jerk(result.path[1:1]) == 0
    @test path_time_span(result.path) ≈ result.path[end].t - result.path[1].t
    @test path_time_span(Node{Float64}[]) == 0
    @test path_time_span(result.path[1:1]) == 0
    @test path_within_limits(Node{Float64}[], lim)
    @test path_time_consistent(Node{Float64}[], lim)
    @test path_kinematics_consistent(Node{Float64}[], lim)
    bad = [Node(0.0, 0.0, lim.v_max + 10, 0.0, 0.0)]
    @test !path_within_limits(bad, lim)
    jagged = [Node(0.0, 0.0, 1.0, 0.0, 0.0), Node(lim.t_step * 3, 1.0, 1.0, 0.0, 0.0)]
    @test !path_time_consistent(jagged, lim)
    # Break constant-acceleration kinematics while keeping Δt = t_step
    broken = [
        Node(0.0, 0.0, 1.0, 0.0, 0.0),
        Node(lim.t_step, 10.0, 1.0, 0.0, 0.0),  # s should be ≈ 1*dt, not 10
    ]
    @test path_time_consistent(broken, lim)
    @test !path_kinematics_consistent(broken, lim)
    # Hand-built legal step matches neighbor_nodes formula
    a0 = 0.5
    dt = lim.t_step
    v0 = 2.0
    s0 = 1.0
    legal = [
        Node(0.0, s0, v0, 0.0, 0.0),
        Node(dt, s0 + v0 * dt + 0.5 * a0 * dt^2, v0 + a0 * dt, a0, (a0 - 0.0) / dt),
    ]
    @test path_kinematics_consistent(legal, lim)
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
    # Keep a nonempty frontier so the budget, rather than exhaustion, stops us.
    for budget in (1, 4)
        bounded = search_path(Node(0, 0, 0, 0, 0), goal; max_expansions=budget)
        @test !bounded.found
        @test bounded.expanded == budget
        @test bounded.generated > budget
    end
    # A goal already generated at the limit may still be accepted without
    # expanding another node's successors.
    exact_lim = SearchLimits(a_min=-1.0, a_max=1.0, a_num=3)
    at_budget = search_path(Node(0, 0, 0, 0, 0), Node(0.25, 0, 0, 0, 0);
                           lim=exact_lim, goal_mode=GoalExact, max_expansions=1)
    @test at_budget.found
    @test at_budget.expanded == 1
    # Impossible: already past t_max with nowhere to go.
    stuck = search_path(Node(5.0, 0.0, 0.0, 0.0, 0.0), goal;
                        lim=SearchLimits(t_max=1.0, s_max=1e9), max_expansions=10)
    # At t=t_max the goal test may fire; if not, search must terminate cleanly.
    @test stuck.found || isempty(stuck.path)
end

@testset "LonActor yield / overtake predicates" begin
    lead = LonActor(20.0, 10.0, 0.0)
    @test actor_s(lead, 0.0) ≈ 20.0
    @test actor_s(lead, 2.0) ≈ 40.0
    @test actor_v(lead, 2.0) ≈ 10.0
    braking = LonActor(30.0, 12.0, -2.0)
    @test actor_v(braking, 2.0) ≈ 8.0
    @test actor_s(braking, 2.0) ≈ 30.0 + 12.0 * 2 - 0.5 * 2 * 4
    @test_throws ArgumentError LonActor(0.0, Inf, 0.0)
    ego_ok = Node(1.0, 10.0, 12.0, 0.0, 0.0)
    # At t=1, lead s = 30; ego s = 10 → bumper gap 20
    @test yield_gap_ok(ego_ok, lead; gap=8.0)
    @test !yield_gap_ok(Node(1.0, 25.0, 12.0, 0.0, 0.0), lead; gap=8.0)  # 25+8 > 30
    @test ahead_gap_ok(Node(1.0, 35.0, 14.0, 0.0, 0.0), lead; gap=5.0)  # 35 >= 30+5
    @test !ahead_gap_ok(Node(1.0, 32.0, 14.0, 0.0, 0.0), lead; gap=5.0)
    # Synthetic overtake path: behind then ahead
    pass = [
        Node(0.0, 5.0, 15.0, 0.0, 0.0),
        Node(1.0, 20.0, 15.0, 0.0, 0.0),
        Node(2.0, 45.0, 15.0, 0.0, 0.0),  # lead at 40 → ahead by 5
    ]
    ot = path_overtakes(pass, lead; clear_gap=4.0)
    @test ot.overtakes
    @test ot.cross_index == 3
    @test path_min_gap_to(pass, lead) < 0  # crossed in 1D
    @test path_yields_to(pass[1:2], lead; gap=5.0)
    @test !path_yields_to(pass, lead; gap=5.0)
    @test path_yields_to(Node{Float64}[], lead; gap=1.0)
    @test path_min_gap_to(Node{Float64}[], lead) == Inf
    bad_start = search_path(
        Node(0.0, 18.0, 10.0, 0.0, 0.0), Node(1.0, 0.0, 0.0, 0.0, 0.0);
        lim=SearchLimits(t_max=1.0, a_num=3),
        feasible = n -> yield_gap_ok(n, LonActor(20.0, 0.0); gap=5.0),
    )
    @test !bad_start.found && bad_start.expanded == 0
end

@testset "Boundary successors survive floating-point rounding" begin
    # t_max layer: fifteen `t += 0.2` steps give 3.0000000000000004, which the
    # old absolute eps(1.0) slack pruned, so the horizon was never reached.
    lim_t = SearchLimits(t_step=0.2, t_max=3.0, a_num=5, a_min=-2.0, a_max=2.0)
    horizon = search_path(Node(0.0, 0.0, 10.0, 0.0, 0.0), Node(3.0, 30.0, 0.0, 0.0, 0.0);
                          lim=lim_t, max_expansions=20_000)
    @test horizon.found
    @test length(horizon.path) == 16
    @test horizon.path[end].t ≈ lim_t.t_max atol = 1e-9
    @test path_time_consistent(horizon.path, lim_t)

    # Braking onto v_min = 0: e.g. 0.19999999999999696 - 0.2 < 0 was pruned, so
    # here the ego never reached v = 0 and no path could hold behind the wall.
    lim_v = SearchLimits(t_max=6.0, s_max=200.0, a_num=11, v_min=0.0, v_max=28.0,
                         v_cruise=10.0, a_min=-4.0, a_max=4.0, j_min=-8.0, j_max=8.0)
    wall = LonActor(30.0, 0.0, 0.0)
    stop = search_path(Node(0.0, 0.0, 14.0, 0.0, 0.0), Node(6.0, 100.0, 0.0, 0.0, 0.0);
                       lim=lim_v, max_expansions=400_000,
                       feasible = n -> yield_gap_ok(n, wall; gap=2.0))
    @test stop.found
    @test stop.found && stop.path[end].v == 0
    @test stop.found && path_yields_to(stop.path, wall; gap=2.0)
    @test path_within_limits(stop.path, lim_v; atol=0)
    @test path_kinematics_consistent(stop.path, lim_v)
    @test path_edge_cost_sum(stop.path, lim_v) ≈ stop.g_cost atol = 1e-8

    # j_max equal to one grid step per t_step (0.55 / 0.25 = 2.2): rounding in
    # a_next - a used to drop 4 of 20 single-step transitions in each direction.
    lim_j = SearchLimits(j_min=-2.2, j_max=2.2)
    grid = collect(range(lim_j.a_min, lim_j.a_max; length=lim_j.a_num))
    for i in eachindex(grid)
        ns = neighbor_nodes(Node(0.0, 0.0, 15.0, grid[i], 0.0), lim_j)
        @test Set(n.a for n in ns) == Set(grid[max(i - 1, 1):min(i + 1, end)])
        @test all(n -> lim_j.j_min <= n.j <= lim_j.j_max, ns)
    end
end

@testset "Non-finite goal coordinates use the goal-test fallbacks" begin
    lim = SearchLimits(t_max=6.0, s_max=40.0, a_num=9, v_cruise=15.0, v_max=25.0)
    start = Node(0.0, 0.0, 10.0, 0.0, 0.0)
    ref = search_path(start, Node(6.0, lim.s_max, 0.0, 0.0, 0.0); lim=lim,
                      goal_mode=GoalDistance)
    @test ref.found
    # GoalDistance documents s_max as the fallback for a non-finite goal.s; the
    # heuristic used to turn every priority into Inf / NaN instead.
    for s_goal in (Inf, NaN)
        r = search_path(start, Node(6.0, s_goal, 0.0, 0.0, 0.0); lim=lim,
                        goal_mode=GoalDistance)
        @test r.found
        @test r.g_cost == ref.g_cost
        @test r.path == ref.path
    end
    # GoalHorizon ends at lim.t_max, so that is the heuristic's time target
    # when goal.t is non-finite (previously 73.48 vs 32.92 here).
    lim_h = SearchLimits(t_max=3.0, s_max=80.0, a_num=11, v_cruise=12.2148)
    start_h = Node(0.0, 0.0, 12.2148, 0.0, 0.0)
    ref_h = search_path(start_h, Node(lim_h.t_max, 17.6424, 0.0, 0.0, 0.0); lim=lim_h)
    @test ref_h.found
    for t_goal in (Inf, NaN)
        r = search_path(start_h, Node(t_goal, 17.6424, 0.0, 0.0, 0.0); lim=lim_h)
        @test r.g_cost == ref_h.g_cost
        @test r.path == ref_h.path
    end
end

@testset "Search is invariant to a start-time shift" begin
    # With t_step = 0.25, absolute round(t / t_step) maps t = 0.375 and 0.625
    # to the same bin, so a successor collided with its closed parent.
    wall = LonActor(5.0, 0.0, 0.0)
    shifted(r, t0) = [(n.t - t0, n.s, n.v, n.a, n.j) for n in r.path]
    runs = Dict{Float64,Any}()
    for t0 in (0.0, 0.125, 0.375)
        lim = SearchLimits(t_max=2.0 + t0, a_num=11, a_min=-4.0, a_max=4.0,
                           j_min=-8.0, j_max=8.0)
        wait = search_path(Node(t0, 0.0, 0.0, 0.0, 0.0), Node(2.0 + t0, 0.0, 0.0, 0.0, 0.0);
                           lim=lim, feasible = n -> yield_gap_ok(n, wall; gap=4.0))
        launch = search_path(Node(t0, 0.0, 0.0, 0.0, 0.0), Node(2.0 + t0, 3.0, 0.0, 0.0, 0.0);
                             lim=lim, goal_mode=GoalDistance)
        @test wait.found && launch.found
        runs[t0] = (wait, launch)
    end
    for t0 in (0.125, 0.375), k in 1:2
        a, b = runs[0.0][k], runs[t0][k]
        @test b.g_cost ≈ a.g_cost atol = 1e-9
        @test b.expanded == a.expanded
        pa, pb = shifted(a, 0.0), shifted(b, t0)
        @test length(pb) == length(pa)
        @test all(all(isapprox.(x, y; atol=1e-9)) for (x, y) in zip(pa, pb))
    end
    @test runs[0.125][1].g_cost ≈ 4.0 atol = 1e-9  # hold at rest: 8 × t_weight·Δt
end

# ── Fancy scenario suite (search + plots) ─────────────────────────────────
mkpath(PLOT_DIR)
apply_astar_theme!()

@testset "Fancy scenarios + plot gallery" begin
    stats_rows = NamedTuple[]

    # 1) Notebook-style cruise hold to horizon (GoalHorizon: t≈t_max)
    lim_cruise = SearchLimits(t_max=5.0, s_max=80.0, a_num=11, v_cruise=12.2148)
    start_c = Node(0.0, 0.0, 12.2148, 0.0, 0.0)
    goal_c = Node(5.0, 17.6424, 0.0, 0.0, 0.0)
    cruise = search_path(start_c, goal_c; lim=lim_cruise, max_expansions=50_000)
    assert_feasible_path(cruise, lim_cruise)
    @test cruise.path[end].t ≈ lim_cruise.t_max atol = 0.15
    m_c = path_metrics(cruise.path)
    @test m_c.distance > 1.0
    @test m_c.peak_abs_v >= cruise.path[1].v - 1e-9
    push!(stats_rows, (;
        name = "cruise",
        expanded = cruise.expanded,
        generated = cruise.generated,
        cost = cruise.g_cost,
        jerk_flips = path_jerk_sign_changes(cruise.path),
        accel_flips = path_accel_sign_changes(cruise.path),
        peak_j = m_c.peak_abs_j,
    ))
    save_svaj_plot(joinpath(PLOT_DIR, "cruise_hold_svaj.png"), cruise, lim_cruise;
                   title_prefix = "Cruise hold")
    save_phase_portrait(joinpath(PLOT_DIR, "cruise_phase.png"), cruise, lim_cruise;
                        title = "Cruise hold phase")

    # 2) Soft launch from rest — GoalDistance forces travel (Horizon alone prefers sit still)
    lim_launch = SearchLimits(
        t_max=6.0, s_max=100.0, a_num=11,
        v_min=0.0, v_max=20.0, v_cruise=10.0,
        a_min=-4.0, a_max=3.5, j_min=-6.0, j_max=6.0,
    )
    launch_target = 20.0
    launch = search_path(
        Node(0.0, 0.0, 0.0, 0.0, 0.0),
        Node(6.0, launch_target, 10.0, 0.0, 0.0);
        lim = lim_launch,
        goal_mode = GoalDistance,
        max_expansions = 80_000,
    )
    assert_feasible_path(launch, lim_launch)
    @test launch.path[1].v ≈ 0 atol = 1e-12
    @test launch.path[end].s >= launch_target - 1e-9
    @test maximum(n.v for n in launch.path) > 4.0
    push!(stats_rows, (;
        name = "launch",
        expanded = launch.expanded,
        generated = launch.generated,
        cost = launch.g_cost,
        jerk_flips = path_jerk_sign_changes(launch.path),
        accel_flips = path_accel_sign_changes(launch.path),
        peak_j = path_metrics(launch.path).peak_abs_j,
    ))
    save_svaj_plot(joinpath(PLOT_DIR, "soft_launch_svaj.png"), launch, lim_launch;
                   title_prefix = "Soft launch 0->s>=$(Int(launch_target))")

    # 3) Hard brake from high speed while covering distance
    lim_brake = SearchLimits(
        t_max=5.0, s_max=100.0, a_num=11,
        v_min=0.0, v_max=30.0, v_cruise=5.0,
        a_min=-6.0, a_max=2.0, j_min=-10.0, j_max=10.0,
    )
    brake_target = 30.0
    brake = search_path(
        Node(0.0, 0.0, 22.0, 0.0, 0.0),
        Node(5.0, brake_target, 0.0, 0.0, 0.0);
        lim = lim_brake,
        goal_mode = GoalDistance,
        max_expansions = 80_000,
    )
    assert_feasible_path(brake, lim_brake)
    @test brake.path[1].v > 20.0
    @test brake.path[end].s >= brake_target - 1e-9
    # Prefer slowing toward the low cruise bias at least somewhere on the path.
    @test minimum(n.v for n in brake.path) < brake.path[1].v - 2.0
    push!(stats_rows, (;
        name = "brake",
        expanded = brake.expanded,
        generated = brake.generated,
        cost = brake.g_cost,
        jerk_flips = path_jerk_sign_changes(brake.path),
        accel_flips = path_accel_sign_changes(brake.path),
        peak_j = path_metrics(brake.path).peak_abs_j,
    ))
    save_svaj_plot(joinpath(PLOT_DIR, "hard_brake_svaj.png"), brake, lim_brake;
                   title_prefix = "Hard brake 22->s>=$(Int(brake_target))")
    save_phase_portrait(joinpath(PLOT_DIR, "brake_phase.png"), brake, lim_brake;
                        title = "Hard brake phase")

    # 4) Soft vs hard jerk envelopes (same GoalDistance BVP, different |j|_max)
    lim_soft_j = SearchLimits(
        t_max=5.0, s_max=100.0, a_num=9,
        v_cruise=12.0, j_min=-3.0, j_max=3.0,
    )
    lim_hard_j = SearchLimits(
        t_max=5.0, s_max=100.0, a_num=9,
        v_cruise=12.0, j_min=-12.0, j_max=12.0,
    )
    s0 = Node(0.0, 0.0, 8.0, 0.0, 0.0)
    g0 = Node(5.0, 25.0, 0.0, 0.0, 0.0)
    soft = search_path(s0, g0; lim=lim_soft_j, goal_mode=GoalDistance, max_expansions=60_000)
    hard = search_path(s0, g0; lim=lim_hard_j, goal_mode=GoalDistance, max_expansions=60_000)
    assert_feasible_path(soft, lim_soft_j)
    assert_feasible_path(hard, lim_hard_j)
    @test soft.path[end].s >= 25.0 - 1e-9
    @test hard.path[end].s >= 25.0 - 1e-9
    @test path_metrics(soft.path).peak_abs_j <= lim_soft_j.j_max + 1e-9
    @test path_metrics(hard.path).peak_abs_j <= lim_hard_j.j_max + 1e-9
    @test all(n -> abs(n.j) <= lim_soft_j.j_max + 1e-9, soft.path)
    push!(stats_rows, (;
        name = "soft_j",
        expanded = soft.expanded,
        generated = soft.generated,
        cost = soft.g_cost,
        jerk_flips = path_jerk_sign_changes(soft.path),
        accel_flips = path_accel_sign_changes(soft.path),
        peak_j = path_metrics(soft.path).peak_abs_j,
    ))
    push!(stats_rows, (;
        name = "hard_j",
        expanded = hard.expanded,
        generated = hard.generated,
        cost = hard.g_cost,
        jerk_flips = path_jerk_sign_changes(hard.path),
        accel_flips = path_accel_sign_changes(hard.path),
        peak_j = path_metrics(hard.path).peak_abs_j,
    ))
    save_jerk_compare(joinpath(PLOT_DIR, "jerk_envelope_compare.png"),
                      soft, hard, lim_soft_j, lim_hard_j)

    # 5) GoalDistance: travel at least target_s before horizon
    lim_dist = SearchLimits(
        t_max=6.0, s_max=200.0, a_num=9,
        v_cruise=15.0, v_max=25.0,
    )
    target_s = 35.0
    dist = search_path(
        Node(0.0, 0.0, 10.0, 0.0, 0.0),
        Node(6.0, target_s, 0.0, 0.0, 0.0);
        lim = lim_dist,
        goal_mode = GoalDistance,
        max_expansions = 80_000,
    )
    @test dist.found
    @test dist.path[end].s >= target_s - 1e-9
    @test path_within_limits(dist.path, lim_dist)
    @test path_kinematics_consistent(dist.path, lim_dist)
    @test path_edge_cost_sum(dist.path, lim_dist) ≈ dist.g_cost atol = 1e-8
    push!(stats_rows, (;
        name = "goal_s",
        expanded = dist.expanded,
        generated = dist.generated,
        cost = dist.g_cost,
        jerk_flips = path_jerk_sign_changes(dist.path),
        accel_flips = path_accel_sign_changes(dist.path),
        peak_j = path_metrics(dist.path).peak_abs_j,
    ))
    save_svaj_plot(joinpath(PLOT_DIR, "goal_distance_svaj.png"), dist, lim_dist;
                   title_prefix = "GoalDistance s>=$(Int(target_s))")

    # 6) Yield to a slower lead — gap-constrained car following
    lim_yield = SearchLimits(
        t_max=5.0, s_max=100.0, a_num=11,
        v_min=0.0, v_max=25.0, v_cruise=10.0,
        a_min=-6.0, a_max=3.0, j_min=-10.0, j_max=10.0,
    )
    lead = LonActor(28.0, 8.0, 0.0)          # ahead, slower
    yield_gap = 6.0
    yield_ok = n -> yield_gap_ok(n, lead; gap=yield_gap)
    @test yield_ok(Node(0.0, 0.0, 16.0, 0.0, 0.0))
    yielded = search_path(
        Node(0.0, 0.0, 16.0, 0.0, 0.0),
        Node(5.0, 80.0, 0.0, 0.0, 0.0);
        lim = lim_yield,
        goal_mode = GoalHorizon,
        max_expansions = 80_000,
        feasible = yield_ok,
    )
    assert_feasible_path(yielded, lim_yield)
    @test path_yields_to(yielded.path, lead; gap=yield_gap)
    @test path_min_gap_to(yielded.path, lead) >= yield_gap - 1e-6
    # Must slow toward / below lead speed (car-following), not blast past.
    @test minimum(n.v for n in yielded.path) < 16.0 - 2.0
    @test !path_overtakes(yielded.path, lead; clear_gap=0.0).overtakes
    push!(stats_rows, (;
        name = "yield",
        expanded = yielded.expanded,
        generated = yielded.generated,
        cost = yielded.g_cost,
        jerk_flips = path_jerk_sign_changes(yielded.path),
        accel_flips = path_accel_sign_changes(yielded.path),
        peak_j = path_metrics(yielded.path).peak_abs_j,
    ))
    save_svaj_plot(joinpath(PLOT_DIR, "yield_lead_svaj.png"), yielded, lim_yield;
                   title_prefix = "Yield lead v=8 gap=$(Int(yield_gap))")
    save_traffic_st_plot(joinpath(PLOT_DIR, "yield_lead_st.png"), yielded, lead;
                         title = "Yield to lead · s-t gap band", gap = yield_gap,
                         actor_label = "lead")

    # Unconstrained twin aiming just behind the lead → invades the bumper gap.
    invade_target = actor_s(lead, lim_yield.t_max) - 1.0  # residual gap ≈ 1 < yield_gap
    free_follow = search_path(
        Node(0.0, 0.0, 16.0, 0.0, 0.0),
        Node(5.0, invade_target, 0.0, 0.0, 0.0);
        lim = lim_yield,
        goal_mode = GoalDistance,
        max_expansions = 80_000,
    )
    @test free_follow.found
    @test free_follow.path[end].s >= invade_target - 1e-9
    @test path_min_gap_to(free_follow.path, lead) < yield_gap
    # Same target with yield wall: either fails or stops short of invade_target.
    gated = search_path(
        Node(0.0, 0.0, 16.0, 0.0, 0.0),
        Node(5.0, invade_target, 0.0, 0.0, 0.0);
        lim = lim_yield,
        goal_mode = GoalDistance,
        max_expansions = 80_000,
        feasible = yield_ok,
    )
    @test !gated.found || gated.path[end].s + yield_gap <= actor_s(lead, gated.path[end].t) + 1e-6
    @test !gated.found || gated.path[end].s < invade_target - 0.5

    # 7) Overtake slower other — adjacent-lane 1D projection (no yield wall)
    lim_ot = SearchLimits(
        t_max=6.0, s_max=120.0, a_num=11,
        v_min=0.0, v_max=28.0, v_cruise=18.0,
        a_min=-4.0, a_max=4.0, j_min=-8.0, j_max=8.0,
    )
    other = LonActor(15.0, 9.0, 0.0)         # ahead but slower
    clear_gap = 4.0
    # Target: clear past where other will be near horizon.
    ot_target = actor_s(other, lim_ot.t_max) + clear_gap + 2.0
    overtakes = search_path(
        Node(0.0, 0.0, 14.0, 0.0, 0.0),
        Node(6.0, ot_target, 0.0, 0.0, 0.0);
        lim = lim_ot,
        goal_mode = GoalDistance,
        max_expansions = 100_000,
    )
    assert_feasible_path(overtakes, lim_ot)
    ot_info = path_overtakes(overtakes.path, other; clear_gap=clear_gap)
    @test ot_info.overtakes
    @test overtakes.path[1].s < actor_s(other, 0.0)
    @test ahead_gap_ok(overtakes.path[end], other; gap=clear_gap)
    @test maximum(n.v for n in overtakes.path) > other.v0 + 1.0
    push!(stats_rows, (;
        name = "overtake",
        expanded = overtakes.expanded,
        generated = overtakes.generated,
        cost = overtakes.g_cost,
        jerk_flips = path_jerk_sign_changes(overtakes.path),
        accel_flips = path_accel_sign_changes(overtakes.path),
        peak_j = path_metrics(overtakes.path).peak_abs_j,
    ))
    save_svaj_plot(joinpath(PLOT_DIR, "overtake_other_svaj.png"), overtakes, lim_ot;
                   title_prefix = "Overtake other v=9")
    save_traffic_st_plot(joinpath(PLOT_DIR, "overtake_other_st.png"), overtakes, other;
                         title = "Overtake other · s-t crossing", overtake = ot_info,
                         actor_label = "other")

    # Same overtake goal but locked behind yield wall → cannot pass.
    blocked = search_path(
        Node(0.0, 0.0, 14.0, 0.0, 0.0),
        Node(6.0, ot_target, 0.0, 0.0, 0.0);
        lim = lim_ot,
        goal_mode = GoalDistance,
        max_expansions = 80_000,
        feasible = n -> yield_gap_ok(n, other; gap=clear_gap),
    )
    @test !blocked.found || !path_overtakes(blocked.path, other; clear_gap=clear_gap).overtakes
    if blocked.found
        @test path_yields_to(blocked.path, other; gap=clear_gap)
        @test blocked.path[end].s + clear_gap <= actor_s(other, blocked.path[end].t) + 1e-6
    end
    # Plot the free overtake vs a yielded "stuck behind" horizon follow for contrast.
    stuck_behind = search_path(
        Node(0.0, 0.0, 14.0, 0.0, 0.0),
        Node(6.0, 100.0, 0.0, 0.0, 0.0);
        lim = lim_ot,
        goal_mode = GoalHorizon,
        max_expansions = 80_000,
        feasible = n -> yield_gap_ok(n, other; gap=clear_gap),
    )
    @test stuck_behind.found
    @test path_yields_to(stuck_behind.path, other; gap=clear_gap)
    @test !path_overtakes(stuck_behind.path, other; clear_gap=0.0).overtakes
    save_traffic_st_plot(joinpath(PLOT_DIR, "overtake_blocked_st.png"), stuck_behind, other;
                         title = "Blocked overtake · forced yield", gap = clear_gap,
                         actor_label = "other")

    # 8) Neighbor fan from cruise and from hot accel
    lim_fan = SearchLimits(a_num=15, j_min=-8.0, j_max=8.0)
    save_neighbor_fan(joinpath(PLOT_DIR, "neighbor_fan_cruise.png"),
                      Node(0.0, 0.0, 12.0, 0.0, 0.0), lim_fan;
                      title = "Neighbor fan · a0=0 cruise")
    save_neighbor_fan(joinpath(PLOT_DIR, "neighbor_fan_hot.png"),
                      Node(0.0, 0.0, 12.0, lim_fan.a_max, 0.0), lim_fan;
                      title = "Neighbor fan · a0=a_max (jerk-clipped)")
    hot_ns = neighbor_nodes(Node(0.0, 0.0, 12.0, lim_fan.a_max, 0.0), lim_fan)
    cold_ns = neighbor_nodes(Node(0.0, 0.0, 12.0, 0.0, 0.0), lim_fan)
    @test length(hot_ns) < length(cold_ns)  # jerk wall prunes upward a_next

    # 9) Aggregate search / comfort charts
    save_search_stats(joinpath(PLOT_DIR, "search_budget.png"), stats_rows)
    save_comfort_radar(joinpath(PLOT_DIR, "comfort_proxies.png"), stats_rows)

    # 10) Gallery dashboard — include yield / overtake panels
    ts_c = path_timeseries(cruise.path)
    ts_y = path_timeseries(yielded.path)
    ts_o = path_timeseries(overtakes.path)
    ts_d = path_timeseries(dist.path)
    s_lead = [actor_s(lead, t) for t in ts_y.t]
    s_other = [actor_s(other, t) for t in ts_o.t]
    g1 = plot(ts_c.t, ts_c.v; lw = 2.2, color = C_TEAL, label = false, ylabel = "v",
              title = "cruise v(t)")
    g2 = plot(ts_y.t, ts_y.s; lw = 2.2, color = C_TEAL, label = "ego", ylabel = "s",
              title = "yield s(t)")
    plot!(g2, ts_y.t, s_lead; lw = 1.8, ls = :dash, color = C_AMBER, label = "lead")
    g3 = plot(ts_o.t, ts_o.s; lw = 2.2, color = C_TEAL, label = "ego",
              xlabel = "t", ylabel = "s", title = "overtake s(t)")
    plot!(g3, ts_o.t, s_other; lw = 1.8, ls = :dash, color = C_AMBER, label = "other")
    scatter!(g3, [ot_info.cross_t], [ts_o.s[ot_info.cross_index]]; color = C_LIME, ms = 5,
             label = false)
    g4 = plot(ts_d.t, ts_d.s; lw = 2.4, color = C_SKY, label = false,
              xlabel = "t", ylabel = "s", title = "GoalDistance s(t)")
    hline!(g4, [target_s]; ls = :dash, color = C_LIME, label = "target", alpha = 0.8)
    save_gallery(joinpath(PLOT_DIR, "gallery_dashboard.png"); pairs = [
        ("Cruise velocity", g1),
        ("Yield to lead", g2),
        ("Overtake other", g3),
        ("Distance goal", g4),
    ])

    # Sanity: every PNG exists and is nonempty
    expected = [
        "cruise_hold_svaj.png",
        "cruise_phase.png",
        "soft_launch_svaj.png",
        "hard_brake_svaj.png",
        "brake_phase.png",
        "jerk_envelope_compare.png",
        "goal_distance_svaj.png",
        "yield_lead_svaj.png",
        "yield_lead_st.png",
        "overtake_other_svaj.png",
        "overtake_other_st.png",
        "overtake_blocked_st.png",
        "neighbor_fan_cruise.png",
        "neighbor_fan_hot.png",
        "search_budget.png",
        "comfort_proxies.png",
        "gallery_dashboard.png",
    ]
    for name in expected
        p = joinpath(PLOT_DIR, name)
        @test isfile(p)
        @test filesize(p) > 1_000
    end
end


@testset "Invalid terminal starts" begin
    lim = SearchLimits()
    for start in (Node(lim.t_max, 0, lim.v_max + 1, 0, 0),
                  Node(lim.t_max, 0, 0, lim.a_max + 1, 0),
                  Node(lim.t_max, 0, 0, 0, lim.j_max + 1),
                  Node(lim.t_max, lim.s_min - 1, 0, 0, 0),
                  Node(lim.t_max + 1, lim.s_max, 0, 0, 0))
        result = search_path(start, Node(lim.t_max, lim.s_max, 0, 0, 0); lim)
        @test !result.found
        @test isempty(result.path)
    end
end

@testset "Start validation before lattice and callbacks" begin
    lim = SearchLimits()
    goal = Node(lim.t_max, lim.s_max, 0, 0, 0)
    for start in (Node(NaN, 0, 0, 0, 0), Node(0, Inf, 0, 0, 0),
                  Node(-1, 0, 0, 0, 0), Node(0, 0, NaN, 0, 0))
        result = search_path(start, goal; lim, feasible=n -> error("invalid start reached callback"))
        @test !result.found && isempty(result.path)
        @test result.expanded == result.generated == 0
    end
    for start in (Node(lim.t_max, 0, lim.v_min, lim.a_min, lim.j_min),
                  Node(lim.t_max, 0, lim.v_max, lim.a_max, lim.j_max),
                  Node(0, lim.s_max + 1, 0, 0, 0))
        @test search_path(start, goal; lim).found
    end
end

@testset "Continuous limits" begin
    lim = SearchLimits(t_step=1., v_min=-2., v_max=3., v_cruise=1.,
        a_min=-2., a_max=2., a_num=3, j_min=-5., j_max=5.)
    ns = neighbor_nodes(Node(0., .1, -1., 0., 0.), lim)
    @test !any(n -> n.a == 2., ns)
    limwide = SearchLimits(t_step=1., v_max=1e8, v_cruise=1.,
        a_min=-1., a_max=1., a_num=3)
    ns = neighbor_nodes(Node(0., 10., .5, 0., 0.), limwide)
    @test !any(n -> n.a == -1., ns)
    limupper = SearchLimits(t_step=1., v_min=-1e8, v_max=1., v_cruise=1.,
        a_min=-1., a_max=1., a_num=3)
    @test !any(n -> n.a == 1.,
        neighbor_nodes(Node(0., 10., .5, 0., 0.), limupper))
    limjerk = SearchLimits(t_step=1., a_min=-2., a_max=2., a_num=5,
        j_min=-1., j_max=1e8)
    @test !any(n -> n.j < -1. || n.a < -1.,
        neighbor_nodes(Node(0., 10., 5., 0., 0.), limjerk))
    # The interior minimum touches the boundary exactly and remains feasible.
    @test any(n -> n.a == 2.,
        neighbor_nodes(Node(0., .25, -1., 0., 0.), lim))
end

@testset "Unselected acceleration does not relax velocity bounds" begin
    lim = SearchLimits(t_step=1., a_min=-1., a_max=1e15, a_num=2)
    @test !any(n -> n.a == -1., neighbor_nodes(Node(0., 10., .5, 0., 0.), lim))
    limlong = SearchLimits(t_step=1., t_max=1e15, a_min=-1., a_max=1., a_num=3)
    @test !any(n -> n.a == -1., neighbor_nodes(Node(0., 10., .5, 0., 0.), limlong))
end
@testset "Path audit includes continuous position minimum" begin
    lim = SearchLimits(t_step=1., v_min=-2., v_max=3., v_cruise=1.,
        a_min=-2., a_max=2., a_num=3, j_min=-5., j_max=5.)
    @test !path_within_limits([Node(0., .1, -1., 0., 0.), Node(1., .1, 1., 2., 2.)], lim)
    @test path_within_limits([Node(0., .25, -1., 0., 0.), Node(1., .25, 1., 2., 2.)], lim; atol=0)
    @test !path_within_limits([Node(0., -.1, 0., 0., 0.)], lim)
end


@testset "Continuous traffic gap on constant-acceleration edges" begin
    start = Node(0., 0., 1., 0., 0.)
    stop = Node(1., 1., 1., 0., 0.)
    actor = LonActor(.2, 0., 2.)
    path = [start, stop]
    @test yield_gap_ok(start, actor; gap=0.)
    @test yield_gap_ok(stop, actor; gap=0.)
    @test path_yields_to(path, actor; gap=0.)
    @test path_min_gap_to(path, actor) ≈ .2
    @test edge_min_gap_to(start, stop, actor) ≈ -.05
    @test path_min_gap_to(path, actor; continuous=true) ≈ -.05
    @test !edge_yield_gap_ok(start, stop, actor; gap=0.)
    @test !path_yields_to(path, actor; gap=0., continuous=true)
    @test path_min_gap_to(Node{Float64}[], actor; continuous=true) == Inf
    @test path_yields_to(Node{Float64}[], actor; gap=0., continuous=true)
    @test path_min_gap_to([start], actor; continuous=true) ≈ .2

    # Absolute-time actor motion must give the same minimum after a time shift.
    shift = 8.125
    shifted_start = Node(shift, 0., 1., 0., 0.)
    shifted_stop = Node(shift + 1., 1., 1., 0., 0.)
    shifted_actor = LonActor(.2 + shift^2, -2shift, 2.)
    @test edge_min_gap_to(shifted_start, shifted_stop, shifted_actor) ≈ -.05 atol=1e-12
    # A vertex that exactly touches the required gap is accepted with zero slack.
    touching = LonActor(.25, 0., 2.)
    @test edge_min_gap_to(start, stop, touching) == 0.
    @test edge_yield_gap_ok(start, stop, touching; gap=0., atol=0.)
    @test !edge_yield_gap_ok(start, stop, touching; gap=1e-6, atol=0.)
    @test edge_yield_gap_ok(start, stop, touching; gap=1e-6, atol=1e-6)
    for lead in (LonActor(.5, 2., 0.), LonActor(2., 0., -1.))
        @test edge_min_gap_to(start, stop, lead) ≈
            min(lead.s0, actor_s(lead, 1.) - 1.)
    end
    @test edge_min_gap_to(start, start, actor) ≈ .2
    @test_throws ArgumentError edge_min_gap_to(stop, start, actor)
    @test_throws ArgumentError edge_min_gap_to(start, Node(Inf, 1., 1., 0., 0.), actor)
    @test_throws ArgumentError edge_yield_gap_ok(start, stop, actor; gap=NaN)
    @test_throws ArgumentError edge_yield_gap_ok(start, stop, actor; gap=0., atol=-1.)
    @test_throws ArgumentError edge_yield_gap_ok(start, stop, actor; gap=Inf)

    # Independently sample each relative trajectory. The closest grid point
    # misses a quadratic minimum by at most |relative_a| * dt^2 / (8N^2).
    samples = 2000
    for i in 1:100
        t0 = 2sin(i)
        dt = .1 + abs(cos(3i))
        s0, v0, acc = sin(2i), 3cos(i), 2sin(5i)
        a = Node(t0, s0, v0, -1., 0.)
        b = Node(t0 + dt, s0 + v0*dt + acc*dt^2/2, v0 + acc*dt, acc, 0.)
        lead = LonActor(2cos(2i), 3sin(3i), 2cos(7i))
        exact = edge_min_gap_to(a, b, lead)
        dense = minimum(actor_s(lead, t0 + tau) -
            (s0 + v0*tau + acc*tau^2/2) for tau in range(0., dt; length=samples+1))
        @test exact <= dense + 1e-12
        @test dense - exact <= abs(lead.a - acc) * dt^2 / (8samples^2) + 1e-12
    end
end

@testset "Search edge callbacks and matching traffic audit" begin
    lim = SearchLimits(t_step=1., t_max=1., s_max=10., v_min=0., v_max=2.,
        v_cruise=1., a_min=-1., a_max=1., a_num=3, j_min=-2., j_max=2.)
    start, goal = Node(0., 0., 1., 0., 0.), Node(1., 1., 1., 0., 0.)
    actor = LonActor(.2, 0., 2.)
    node_ok = n -> yield_gap_ok(n, actor; gap=0.)
    edge_ok = (a,b) -> edge_yield_gap_ok(a, b, actor; gap=0.)
    sampled = search_path(start, goal; lim, feasible=node_ok)
    compatible = search_path(start, goal; lim, feasible=node_ok, edge_feasible=nothing)
    @test sampled.path == compatible.path
    @test sampled.g_cost == compatible.g_cost
    @test (sampled.expanded, sampled.generated) == (compatible.expanded, compatible.generated)
    @test sampled.found && sampled.path[end].a == 0.
    @test path_yields_to(sampled.path, actor; gap=0.)
    @test !path_yields_to(sampled.path, actor; gap=0., continuous=true)
    continuous = search_path(start, goal; lim, feasible=node_ok, edge_feasible=edge_ok)
    @test continuous.found
    @test continuous.path[end].a == -1.
    @test continuous.g_cost ≈ 4.1
    @test path_min_gap_to(continuous.path, actor; continuous=true) ≈ 1/30
    @test path_yields_to(continuous.path, actor; gap=0., continuous=true)
    @test path_kinematics_consistent(continuous.path, lim)
    @test path_edge_cost_sum(continuous.path, lim) ≈ continuous.g_cost
    calls = Ref(0)
    rejected = search_path(start, goal; lim, feasible=node_ok,
        edge_feasible=(a,b) -> begin
            calls[] += 1
            @test node_ok(b)
            false
        end)
    @test !rejected.found
    @test rejected.generated == 1
    @test calls[] == 2
    # An edge callback applies only to edges, including zero-edge goal results.
    never_called = (a,b) -> error("callback should not run")
    terminal = Node(1., 0., 1., 0., 0.)
    @test search_path(terminal, goal; lim, edge_feasible=never_called).found
    infeasible = search_path(start, goal; lim, feasible=n -> false,
        edge_feasible=never_called)
    @test !infeasible.found && infeasible.expanded == 0
end


@testset "Common offsets preserve sub-ulp traffic gap" begin
    node = Node(1., 1e16, 0., 0., 0.)
    actor = LonActor(1e16, .5, 0.)
    @test path_min_gap_to([node], actor) == .5
    @test path_min_gap_to([node], actor; continuous=true) == .5
    @test !yield_gap_ok(node, actor; gap=.75, atol=0.)
    @test !ahead_gap_ok(node, actor; gap=.25, atol=0.)
    @test edge_min_gap_to(node, Node(2., 1e16, 0., 0., 0.), actor) == .5
    @test_throws ArgumentError path_min_gap_to([Node(NaN,0.,0.,0.,0.)], actor; continuous=true)
    @test_throws ArgumentError path_yields_to(Node{Float64}[], actor; gap=NaN, continuous=true)
end

@testset "Relative traffic arithmetic under cancellation" begin
    # A high-precision independent reference covers large times and reversals.
    function reference_gap(node, actor)
        setprecision(BigFloat, 8192) do
            t = BigFloat(node.t)
            Float64(BigFloat(actor.s0) + t * BigFloat(actor.v0) +
                BigFloat(actor.a) * t * t / 2 - BigFloat(node.s))
        end
    end
    witnesses = (
        (Node(2., -1e308, 0., 0., 0.), LonActor(1e308, -1e308, 0.)),
        (Node(1e200, 0., 0., 0., 0.), LonActor(0., -.5, 1e-200)),
        (Node(1e200, 0., 0., 0., 0.), LonActor(.25, 1e200, -2.)),
    )
    for (node, actor) in witnesses
        expected = reference_gap(node, actor)
        @test path_min_gap_to([node], actor) == expected
        @test path_min_gap_to([node], actor; continuous=true) == expected
        @test edge_min_gap_to(node, node, actor) == expected
    end
    reversing = LonActor(1e308, -1e308, 0.)
    start = Node(1.5, -5e307, -1e308, 0., 0.)
    stop = Node(2., -1e308, -1e308, 0., 0.)
    @test edge_min_gap_to(start, stop, reversing) == 0.
    @test path_yields_to([start,stop], reversing; gap=0., atol=0., continuous=true)

    # Recover a quarter-unit vertex gap after cancellation of 2^1000 terms.
    tstar = 2.0^500
    actor = LonActor(2.0^1000, -2.0^501, 2.)
    start, stop = Node(0., -.25, 0., 0., 0.), Node(2tstar, -.25, 0., 0., 0.)
    middle = Node(tstar, -.25, 0., 0., 0.)
    @test edge_min_gap_to(start, stop, actor) == .25
    @test path_min_gap_to([start,stop], actor; continuous=true) == .25
    @test path_min_gap_to([middle], actor) == reference_gap(middle, actor) == .25
    @test edge_yield_gap_ok(start, stop, actor; gap=.25, atol=0.)
    @test !edge_yield_gap_ok(start, stop, actor; gap=.5, atol=0.)

    # The overtake detector uses the same relative-coordinate node predicate.
    actor = LonActor(1e16, .5, 0.)
    pass = [Node(1., 1e16, 0., 0., 0.), Node(2., 1e16+4., 0., 0., 0.)]
    @test path_overtakes(pass, actor; clear_gap=1.).overtakes
    @test path_overtakes(pass, actor; clear_gap=1.).cross_index == 2
    for continuous in (false, true)
        @test path_min_gap_to(Node{Float64}[], actor; continuous) == Inf
        @test path_yields_to(Node{Float64}[], actor; gap=0., continuous)
        @test_throws ArgumentError path_yields_to(Node{Float64}[], actor; gap=Inf, continuous)
        @test_throws ArgumentError path_yields_to(Node{Float64}[], actor; gap=0., atol=NaN, continuous)
        for invalid in (Node(NaN, 0., 0., 0., 0.), Node(0., Inf, 0., 0., 0.),
                        Node(0., 0., NaN, 0., 0.), Node(0., 0., 0., Inf, 0.))
            @test_throws ArgumentError path_min_gap_to([invalid], actor; continuous)
            @test_throws ArgumentError path_yields_to([invalid], actor; gap=0., continuous)
        end
    end
end

include("test_optimal.jl")
include("test_clearance.jl")
include("test_lookahead.jl")
include("test_workspace.jl")

println("astar_final_test: all passed")
println("Plots written to: ", PLOT_DIR)
