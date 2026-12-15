include("traj_final.jl")
using .JuliaFunTraj
using Test
using Plots

const ATOL = 1e-5
const PLOT_DIR = get(ENV, "JULIAFUN_PLOT_DIR", joinpath(@__DIR__, "plots"))

# ── visual theme: industrial motion-control (ink + amber + teal) ──────────
const C_BG     = RGB(0.07, 0.08, 0.10)
const C_PANEL  = RGB(0.11, 0.12, 0.15)
const C_GRID   = RGB(0.22, 0.24, 0.28)
const C_TEXT   = RGB(0.88, 0.90, 0.92)
const C_MUTED  = RGB(0.55, 0.58, 0.62)
const C_AMBER  = RGB(0.95, 0.62, 0.18)
const C_TEAL   = RGB(0.20, 0.78, 0.72)
const C_ROSE   = RGB(0.92, 0.38, 0.45)
const C_LIME   = RGB(0.55, 0.85, 0.35)
const C_SKY    = RGB(0.40, 0.65, 0.95)
const AXIS_PAL = [C_TEAL, C_AMBER, C_ROSE, C_SKY, C_LIME]

function apply_traj_theme!()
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

function assert_reaches(tr::TrajectoryResult, sf::PVA; atol = ATOL)
    @test tr.feasible
    sN = tr.knots[end]
    @test isapprox(sN.p, sf.p; atol)
    @test isapprox(sN.v, sf.v; atol)
    @test isapprox(sN.a, sf.a; atol)
    @test all(t -> t >= -1e-12, tr.profile.times)
end

function assert_within_limits(tr::TrajectoryResult, lim::Limits; tol = 1e-4)
    @test within_limits(tr, lim; tol = tol)
    for s in tr.knots
        @test lim.v_min - tol <= s.v <= lim.v_max + tol
        @test lim.a_min - tol <= s.a <= lim.a_max + tol
    end
end

"""Stair-step jerk series aligned with sample timestamps."""
function jerk_stairs(t, j)
    tj = Float64[]
    jj = Float64[]
    for i in eachindex(t)
        push!(tj, t[i])
        push!(jj, j[i])
        if i < length(t)
            push!(tj, t[i + 1])
            push!(jj, j[i])
        end
    end
    return tj, jj
end

"""Phase-boundary times from a profile (cumulative) — provided by JuliaFunTraj."""

function style_axes!(plt)
    plot!(plt; background_color_inside = C_PANEL, grid = true, gridalpha = 0.3)
    return plt
end

function save_pva_plot(path, t, p, v, a, j; title_prefix::AbstractString,
                       lim::Union{Nothing,Limits} = nothing,
                       phase_edges = nothing)
    tj, jj = jerk_stairs(t, j)
    p_j = plot(tj, jj; fillrange = 0, fillalpha = 0.25, fillcolor = C_ROSE,
               linecolor = C_ROSE, lw = 2, label = "jerk", ylabel = "j",
               legend = :topright, title = title_prefix)
    p_a = plot(t, a; fillrange = 0, fillalpha = 0.18, fillcolor = C_AMBER,
               linecolor = C_AMBER, lw = 2, label = false, ylabel = "a")
    p_v = plot(t, v; fillrange = 0, fillalpha = 0.18, fillcolor = C_TEAL,
               linecolor = C_TEAL, lw = 2, label = false, ylabel = "v")
    p_p = plot(t, p; linecolor = C_SKY, lw = 2.5, label = false, ylabel = "p",
               xlabel = "t [s]")
    if lim !== nothing
        hline!(p_a, [lim.a_max, lim.a_min]; ls = :dot, color = C_MUTED, label = false, alpha = 0.7)
        hline!(p_v, [lim.v_max, lim.v_min]; ls = :dot, color = C_MUTED, label = false, alpha = 0.7)
    end
    if phase_edges !== nothing
        for plt in (p_j, p_a, p_v, p_p)
            vline!(plt, phase_edges[2:(end - 1)]; ls = :dash, color = C_GRID,
                   alpha = 0.55, label = false, lw = 1)
        end
    end
    for plt in (p_j, p_a, p_v, p_p)
        style_axes!(plt)
    end
    plt = plot(p_j, p_a, p_v, p_p; layout = (4, 1), size = (960, 980),
               margin = 5Plots.mm, plot_title = "JuliaFunTraj · PVAJ")
    savefig(plt, path)
    return path
end

function save_sync_plot(path, sr::SyncResult; dt = 0.02, title = "Multi-axis time sync")
    n = length(sr.trajectories)
    plt_p = plot(; title = title, ylabel = "position", legend = :outertopright)
    plt_v = plot(; ylabel = "velocity", legend = false)
    plt_a = plot(; ylabel = "acceleration", xlabel = "t [s]", legend = false)
    for i in 1:n
        tr = sr.trajectories[i]
        t, p, v, a, _ = sample_profile(tr.knots[1], tr.profile; dt = dt)
        c = AXIS_PAL[mod1(i, length(AXIS_PAL))]
        plot!(plt_p, t, p; label = "axis $i", color = c, lw = 2.4)
        plot!(plt_v, t, v; color = c, lw = 2.2)
        plot!(plt_a, t, a; color = c, lw = 2.2)
    end
    for plt in (plt_p, plt_v, plt_a)
        vline!(plt, [sr.duration]; label = plt === plt_p ? "T_sync" : false,
               ls = :dash, color = C_AMBER, lw = 1.8)
        style_axes!(plt)
    end
    plt = plot(plt_p, plt_v, plt_a; layout = (3, 1), size = (980, 860), margin = 5Plots.mm)
    savefig(plt, path)
    return path
end

function save_xy_plot(path, samples; title = "TOPICO workspace path")
    x, y = samples.P[1], samples.P[2]
    # speed proxy for color: finite difference
    spd = zeros(length(x))
    for i in 2:length(x)
        spd[i] = hypot(x[i] - x[i - 1], y[i] - y[i - 1])
    end
    spd[1] = spd[min(2, end)]
    plt = plot(x, y; line_z = spd, lw = 3.2, color = :viridis, label = "path",
               aspect_ratio = :equal, xlabel = "x", ylabel = "y", title = title,
               colorbar_title = "Δs", size = (760, 720), legend = :topleft)
    scatter!(plt, [x[1]], [y[1]]; markersize = 9, color = C_LIME, markerstrokewidth = 0,
             label = "start")
    scatter!(plt, [x[end]], [y[end]]; markersize = 9, color = C_ROSE, markerstrokewidth = 0,
             label = "goal")
    # direction ticks
    step = max(1, length(x) ÷ 12)
    for i in step:step:(length(x) - 1)
        plot!(plt, [x[i], x[i + 1]], [y[i], y[i + 1]]; arrow = true, color = C_TEXT,
              alpha = 0.35, lw = 1, label = false)
    end
    style_axes!(plt)
    savefig(plt, path)
    return path
end

function save_phase_portrait(path, t, p, v, a; title = "Phase portrait")
    plt_pv = plot(p, v; line_z = t, lw = 2.8, color = :plasma, label = "p–v",
                  xlabel = "position", ylabel = "velocity", title = title,
                  colorbar_title = "t")
    scatter!(plt_pv, [p[1]], [v[1]]; color = C_LIME, markersize = 8, label = "start")
    scatter!(plt_pv, [p[end]], [v[end]]; color = C_ROSE, markersize = 8, label = "end")
    plt_va = plot(v, a; line_z = t, lw = 2.8, color = :inferno, label = "v–a",
                  xlabel = "velocity", ylabel = "acceleration", colorbar_title = "t")
    scatter!(plt_va, [v[1]], [a[1]]; color = C_LIME, markersize = 8, label = false)
    scatter!(plt_va, [v[end]], [a[end]]; color = C_ROSE, markersize = 8, label = false)
    style_axes!(plt_pv)
    style_axes!(plt_va)
    plt = plot(plt_pv, plt_va; layout = (1, 2), size = (1100, 480), margin = 5Plots.mm)
    savefig(plt, path)
    return path
end

function save_intercept_plot(path, s0, tr, t★, p_w, v_w, a_w; dt = 0.02)
    t, p, v, a, j = sample_profile(tr.knots[1], tr.profile; dt = dt)
    # predicted waypoint trajectory
    tw = range(0, t★; length = length(t))
    pw = [p_w + v_w * τ + 0.5 * a_w * τ^2 for τ in tw]
    plt = plot(t, p; lw = 2.8, color = C_TEAL, label = "chaser p(t)",
               title = "Interception chase", xlabel = "t [s]", ylabel = "position",
               size = (960, 520))
    plot!(plt, tw, pw; lw = 2.4, color = C_AMBER, ls = :dash, label = "waypoint p(t)")
    scatter!(plt, [t★], [pw[end]]; markersize = 10, color = C_ROSE, label = "intercept")
    vline!(plt, [t★]; ls = :dot, color = C_MUTED, label = "t*")
    style_axes!(plt)
    savefig(plt, path)
    return path
end

function save_brake_overlay(path, s_bad, lim, tr)
    br, s_ok = brake_to_feasible(s_bad, lim)
    t_b, p_b, v_b, a_b, j_b = sample_profile(s_bad, br; dt = 0.005)
    t, p, v, a, j = sample_profile(tr.knots[1], tr.profile; dt = 0.01)
    # shift full traj already includes brake; show a zoom on early accel
    plt_a = plot(t, a; lw = 2.4, color = C_AMBER, label = "full a(t)",
                 title = "Brake pre-phase → tracking", ylabel = "a")
    hline!(plt_a, [lim.a_max, lim.a_min]; ls = :dot, color = C_MUTED, label = "a limits")
    vline!(plt_a, [profile_duration(br)]; ls = :dash, color = C_ROSE, label = "brake end")
    plt_v = plot(t, v; lw = 2.4, color = C_TEAL, label = "full v(t)", ylabel = "v",
                 xlabel = "t [s]")
    hline!(plt_v, [lim.v_max, lim.v_min]; ls = :dot, color = C_MUTED, label = false)
    style_axes!(plt_a)
    style_axes!(plt_v)
    plt = plot(plt_a, plt_v; layout = (2, 1), size = (960, 640), margin = 5Plots.mm)
    savefig(plt, path)
    return path
end

function save_sync_mode_compare(path, starts, goals, lims)
    modes = [SyncWait, SyncLimits, SyncPhase]
    names = ["Wait", "Limits", "Phase"]
    colors = [C_ROSE, C_AMBER, C_TEAL]
    plt = plot(; title = "Sync mode comparison (axis 1 position)", xlabel = "t [s]",
               ylabel = "p1", legend = :bottomright, size = (960, 480))
    for (mode, name, c) in zip(modes, names, colors)
        sr = synchronize_axes(starts, goals, lims; sync = true, sync_mode = mode)
        tr = sr.trajectories[1]
        t, p, _, _, _ = sample_profile(tr.knots[1], tr.profile; dt = 0.02)
        plot!(plt, t, p; lw = 2.6, color = c, label = "$name  T=$(round(sr.duration; digits=3))s")
    end
    style_axes!(plt)
    savefig(plt, path)
    return path
end

function save_xyz_path(path, samples; title = "3-DoF workspace trajectory")
    x, y, z = samples.P[1], samples.P[2], samples.P[3]
    plt = plot(x, y, z; lw = 3, color = C_TEAL, label = "path",
               xlabel = "x", ylabel = "y", zlabel = "z", title = title,
               camera = (35, 28), size = (820, 700))
    scatter!(plt, [x[1]], [y[1]], [z[1]]; markersize = 8, color = C_LIME, label = "start")
    scatter!(plt, [x[end]], [y[end]], [z[end]]; markersize = 8, color = C_ROSE, label = "goal")
    # shadow on z=min plane
    z0 = minimum(z) - 0.05 * (maximum(z) - minimum(z) + 1e-9)
    plot!(plt, x, y, fill(z0, length(z)); lw = 1.5, color = C_MUTED, alpha = 0.45,
          label = "shadow")
    savefig(plt, path)
    return path
end

function save_gallery(path; pairs)
    # pairs: Vector of (title, plot)
    n = length(pairs)
    cols = n <= 2 ? n : 2
    rows = cld(n, cols)
    plts = [style_axes!(p) for (_, p) in pairs]
    for (i, (title, _)) in enumerate(pairs)
        plot!(plts[i]; title = title, titlefontsize = 10)
    end
    plt = plot(plts...; layout = (rows, cols), size = (1100, 360 * rows),
               plot_title = "JuliaFunTraj gallery", margin = 4Plots.mm)
    savefig(plt, path)
    return path
end

# ═══════════════════════════════════════════════════════════════════════════
@testset "JuliaFunTraj" begin
    mkpath(PLOT_DIR)
    apply_traj_theme!()

    @testset "kinematics" begin
        p, v, a = step_pva(0.0, 0.0, 0.0, 1.0, 1.0)
        @test p ≈ 1 / 6
        @test v ≈ 1 / 2
        @test a ≈ 1

        s0 = PVA(0.0, 0.0, 0.0)
        pr = Profile([1.0, 1.0], [1.0, -1.0])
        knots = integrate_profile(s0, pr)
        @test length(knots) == 3
        @test knots[2].a ≈ 1
        @test knots[3].a ≈ 0
        @test profile_duration(pr) ≈ 2

        tt, jj = simplify_segments([1e-12, 0.5, 0.5], [1.0, 2.0, 2.0])
        @test tt ≈ [1.0]
        @test jj ≈ [2.0]
    end

    @testset "helpers (notebook bugfixes)" begin
        state = [0.0 0.0 0.0; 0.0 0.0 0.0]
        ag = [0.1, -0.2]
        amax = [0.5 0.5; 0.5 0.5]
        amin = -[0.5 0.5; 0.5 0.5]
        st2, amax2, amin2 = compensate_global(state, ag, amax, amin)
        @test st2[:, 3] ≈ ag
        @test amax2[:, 1] ≈ [0.6, 0.3]
        @test amin2[:, 1] ≈ [-0.4, -0.7]
        @test state[:, 3] ≈ [0.0, 0.0]

        wp = [1.0 0 0 2.0 0.0; 0.0 0 0 0.0 1.0]
        wp2 = evolve_waypoints(wp, [1.0, 2.0])
        @test wp2[:, 1] ≈ [1.0 + 2.0, 0.0 + 0.5 * 1.0 * 4.0]
        @test wp[:, 1] ≈ [1.0, 0.0]

        inp = [1.0, 0.0]
        out = rotate_state(π / 2, inp)
        @test out ≈ [0.0, -1.0] atol = 1e-12
        @test inp ≈ [1.0, 0.0]

        @test feasibility_code(0.0, 0.0, Limits(1, -1, 0.5, -0.5, 1, -1)) == 0x00
        @test feasibility_code(0.0, 0.9, Limits(1, -1, 0.5, -0.5, 1, -1)) == 0x01
        @test feasibility_code(2.0, 0.0, Limits(1, -1, 0.5, -0.5, 1, -1)) == 0x03

        p0 = [0.0]
        v0 = [0.0]
        a0 = [0.0]
        times = [[1.0, 1.0]]
        jerks = [[1.0, -1.0]]
        P, V, A, J = evaluate_at_time(p0, v0, a0, times, jerks, [2.0])
        @test P[1] ≈ 1.0 atol = 1e-12
        @test V[1] ≈ 1.0 atol = 1e-12
        @test A[1] ≈ 0.0 atol = 1e-12
        @test J[1] ≈ -1.0
        @test P[1] != J[1]
    end

    @testset "limits validation" begin
        @test_throws ArgumentError Limits(1, 2, 0.5, -0.5, 1, -1)
        @test_throws ArgumentError Limits(1, -1, 0.5, -0.5, -1, -1)
        @test_throws ArgumentError Limits(1, -1, 0.5, -0.5, 1, 1)
        @test_throws ArgumentError Limits(1, -1, 0.5, -0.5, -Inf, -1)
        @test_throws ArgumentError Limits(1, -1, 0.5, -0.5, 1, Inf)
        @test_throws ArgumentError Limits(1, -1, 0.5, -0.5, -Inf, Inf)
        # Inf jerk allowed for order reduction
        lim∞ = Limits(1.0, -1.0, 0.5, -0.5, Inf, -Inf)
        @test isinf(lim∞.j_max)
    end

    @testset "continuous phase velocity extrema" begin
        lim = Limits(0.5, -0.5, 2.0, -2.0, 2.0, -2.0)
        for direction in (-1.0, 1.0)
            # v(t) = direction * (2t - t²): both endpoint velocities are
            # zero, but the interior extremum at t=1 has magnitude one.
            start = PVA(0.0, 0.0, 2direction)
            profile = Profile([2.0], [-2direction])
            tr = TrajectoryResult(profile, integrate_profile(start, profile), 0, 1, true)
            peaks = peak_states(tr)
            @test peaks.v_min ≈ min(0.0, direction)
            @test peaks.v_max ≈ max(0.0, direction)
            @test !within_limits(tr, lim)
            # The solver's profile-aware guard must reject the same hidden
            # overshoot even though its legacy knot-only check passes.
            @test JuliaFunTraj.knots_respect_limits(tr.knots, lim)
            @test !JuliaFunTraj.knots_respect_limits(tr.knots, lim; profile=profile)
            @test JuliaFunTraj.knots_respect_limits(tr.knots, lim;
                                                    profile=profile, tol=0.5)
            boundary = Limits(1.0, -1.0, 2.0, -2.0, 2.0, -2.0)
            @test JuliaFunTraj.knots_respect_limits(tr.knots, boundary;
                                                    profile=profile, tol=0.0)
            margins = limit_margins(tr, lim)
            @test min(margins.v_lo, margins.v_hi) ≈ -0.5
        end
        # Zero-duration phases and failed-solve sentinels have no interior.
        start = PVA(0.0, 0.0, 2.0)
        profile = Profile([0.0, 2.0], [10.0, -2.0])
        tr = TrajectoryResult(profile, integrate_profile(start, profile), 0, 1, true)
        @test peak_states(tr).v_max ≈ 1.0
        sentinel = TrajectoryResult(Profile([0.0], [0.0]), [start], 0, 1, false)
        @test peak_states(sentinel).v_max == 0.0
        start32 = PVA(0.0f0, 0.0f0, 2.0f0)
        profile32 = Profile(Float32[2], Float32[-2])
        tr32 = TrajectoryResult(profile32, integrate_profile(start32, profile32), 0, 1, true)
        @test peak_states(tr32).v_max === 1.0f0
    end

    @testset "TOTG rest-to-rest" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        s0 = PVA(0.0, 0.0, 0.0)
        sf = PVA(5.0, 0.0, 0.0)
        tr = solve_totg(s0, sf, lim)
        assert_reaches(tr, sf)
        assert_within_limits(tr, lim)
        @test profile_duration(tr.profile) > 0
        dp, dv, da = endpoint_error(tr, sf)
        @test dp < 1e-4 && dv < 1e-4 && da < 1e-4
        peaks = peak_states(tr)
        @test peaks.v_min >= lim.v_min - 1e-4
        @test peaks.v_max <= lim.v_max + 1e-4
        @test peaks.j_min >= lim.j_min - 1e-12
        @test peaks.j_max <= lim.j_max + 1e-12
        @test within_limits(tr, lim; tol = 1e-4)
        @test_throws ArgumentError within_limits(tr, lim; tol = -1)
        margins = limit_margins(tr, lim)
        @test margins.v_lo >= -1e-4 && margins.v_hi >= -1e-4
        @test margins.a_lo >= -1e-4 && margins.a_hi >= -1e-4
        @test margins.j_lo >= -1e-12 && margins.j_hi >= -1e-12
        edges = phase_boundaries(tr.profile)
        @test first(edges) == 0
        @test last(edges) ≈ profile_duration(tr.profile)
        @test length(edges) == length(tr.profile.times) + 1
        @test issorted(edges)
        # Net jerk impulse equals Δa across knots; |j| impulse is nonnegative.
        @test signed_jerk_impulse(tr.profile) ≈
              (tr.knots[end].a - tr.knots[1].a) atol = 1e-9
        @test abs_jerk_impulse(tr.profile) >= abs(signed_jerk_impulse(tr.profile)) - 1e-12
        @test endpoint_within_tol(tr, sf; atol = 1e-3)
        @test !endpoint_within_tol(tr, PVA(100.0, 0.0, 0.0); atol = 1e-3)
        @test_throws ArgumentError endpoint_within_tol(tr, sf; atol = -1)
        hand = Profile([1.0, 2.0], [0.5, -0.25])
        @test signed_jerk_impulse(hand) ≈ 0.5 * 1.0 + (-0.25) * 2.0
        @test abs_jerk_impulse(hand) ≈ 0.5 + 0.5
        @test active_phase_count(tr.profile) >= 1
        @test active_phase_count(tr.profile) <= length(tr.profile.times)
        @test coast_duration(tr.profile) >= 0
        @test coast_duration(tr.profile) <= profile_duration(tr.profile) + 1e-12
        # Hand profile: only the middle zero-jerk phase counts as coast.
        coast_pr = Profile([0.5, 1.0, 0.5], [1.0, 0.0, -1.0])
        @test active_phase_count(coast_pr) == 3
        @test coast_duration(coast_pr) ≈ 1.0
        @test active_phase_count(Profile([0.0, 1.0], [1.0, 0.0])) == 1
        @test jerk_sign_changes(coast_pr) == 1  # +1 → -1 across the coast
        @test jerk_sign_changes(Profile([1.0, 1.0], [1.0, 1.0])) == 0
        @test jerk_sign_changes(tr.profile) >= 0
        @test_throws ArgumentError active_phase_count(tr.profile; time_eps = -1)
        pm = profile_metrics(tr.profile)
        @test pm.duration ≈ profile_duration(tr.profile)
        @test pm.abs_jerk_impulse ≈ abs_jerk_impulse(tr.profile)
        @test pm.mean_abs_jerk ≈ abs_jerk_impulse(tr.profile) / profile_duration(tr.profile)
        @test pm.coast_duration ≈ coast_duration(tr.profile)
        @test pm.active_phases == active_phase_count(tr.profile)
        @test pm.jerk_sign_changes == jerk_sign_changes(tr.profile)
        pm_hand = profile_metrics(coast_pr)
        @test pm_hand.duration ≈ 2.0
        @test pm_hand.abs_jerk_impulse ≈ 1.0  # |1|*0.5 + 0 + |-1|*0.5
        @test pm_hand.mean_abs_jerk ≈ 0.5
        @test pm_hand.coast_duration ≈ 1.0
        @test pm_hand.jerk_sign_changes == 1
        @test profile_metrics(Profile(Float64[], Float64[])).mean_abs_jerk == 0
        @test accel_sign_changes(tr) >= 0
        @test accel_sign_changes(PVA{Float64}[]) == 0
        # Hand knots: +a → −a → +a with a zero in between
        aflip = [PVA(0.0, 0.0, 1.0), PVA(0.0, 0.0, 1.0), PVA(0.0, 0.0, -1.0),
                 PVA(0.0, 0.0, 0.0), PVA(0.0, 0.0, -1.0), PVA(0.0, 0.0, 1.0)]
        @test accel_sign_changes(aflip) == 2
        @test_throws ArgumentError accel_sign_changes(tr; atol = -1)
        @test velocity_sign_changes(tr) >= 0
        vflip = [PVA(0.0, 1.0, 0.0), PVA(0.0, 1.0, 0.0), PVA(0.0, -1.0, 0.0),
                 PVA(0.0, 0.0, 0.0), PVA(0.0, -1.0, 0.0), PVA(0.0, 1.0, 0.0)]
        @test velocity_sign_changes(vflip) == 2
        @test velocity_sign_changes(PVA{Float64}[]) == 0

        t, p, v, a, j = sample_profile(tr.knots[1], tr.profile; dt = 0.02)
        path = joinpath(PLOT_DIR, "totg_rest_to_rest.png")
        save_pva_plot(path, t, p, v, a, j; title_prefix = "TOTG rest→rest  p: 0→5",
                      lim = lim, phase_edges = phase_boundaries(tr.profile))
        @test isfile(path)

        path_ph = joinpath(PLOT_DIR, "totg_phase_portrait.png")
        save_phase_portrait(path_ph, t, p, v, a; title = "Rest→rest phase portrait")
        @test isfile(path_ph)
    end

    @testset "TOTG negative displacement" begin
        lim = Limits(1.2, -0.8, 0.6, -0.4, 1.5, -1.0)
        s0 = PVA(2.0, 0.0, 0.0)
        sf = PVA(-1.0, 0.0, 0.0)
        tr = solve_totg(s0, sf, lim)
        assert_reaches(tr, sf; atol = 1e-3)
        assert_within_limits(tr, lim; tol = 2e-3)
        t, p, v, a, j = sample_profile(s0, tr.profile; dt = 0.02)
        path = joinpath(PLOT_DIR, "totg_negative_move.png")
        save_pva_plot(path, t, p, v, a, j; title_prefix = "Asymmetric limits  p: 2→−1",
                      lim = lim, phase_edges = phase_boundaries(tr.profile))
        @test isfile(path)
    end

    @testset "TOTG zero displacement identity" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        s0 = PVA(1.0, 0.0, 0.0)
        tr = solve_totg(s0, s0, lim)
        @test tr.feasible
        @test profile_duration(tr.profile) ≈ 0 atol = 1e-9
        assert_reaches(tr, s0)
    end

    @testset "TOTG nonzero terminal velocity" begin
        lim = Limits(30.0, 0.0, 5.0, -5.0, 8.0, -8.0)
        s0 = PVA(0.0, 11.0, 0.0)
        sf = PVA(60.0, 15.0, 0.0)
        tr = solve_totg(s0, sf, lim)
        assert_reaches(tr, sf; atol = 5e-4)

        t, p, v, a, j = sample_profile(tr.knots[1], tr.profile; dt = 0.05)
        path = joinpath(PLOT_DIR, "totg_nonzero_vf.png")
        save_pva_plot(path, t, p, v, a, j; title_prefix = "TOTG cruise  v: 11→15",
                      lim = lim, phase_edges = phase_boundaries(tr.profile))
        @test isfile(path)
    end

    @testset "TOTG short move (coast-free cases)" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        s0 = PVA(0.0, 0.0, 0.0)
        sf = PVA(0.2, 0.0, 0.0)
        tr = solve_totg(s0, sf, lim)
        assert_reaches(tr, sf; atol = 1e-4)

        t, p, v, a, j = sample_profile(tr.knots[1], tr.profile; dt = 0.005)
        path = joinpath(PLOT_DIR, "totg_short_move.png")
        save_pva_plot(path, t, p, v, a, j; title_prefix = "Short move  p: 0→0.2",
                      lim = lim, phase_edges = phase_boundaries(tr.profile))
        @test isfile(path)
    end

    @testset "TOTG nonzero terminal acceleration" begin
        lim = Limits(2.0, -2.0, 1.0, -1.0, 3.0, -3.0)
        s0 = PVA(0.0, 0.0, 0.0)
        sf = PVA(1.5, 0.2, 0.3)
        tr = solve_totg(s0, sf, lim)
        assert_reaches(tr, sf; atol = 1e-6)
        @test within_limits(tr,lim;tol=1e-6)
        t, p, v, a, j = sample_profile(s0, tr.profile; dt = 0.01)
        path = joinpath(PLOT_DIR, "totg_nonzero_af.png")
        save_pva_plot(path, t, p, v, a, j; title_prefix = "Nonzero terminal accel",
                      lim = lim)
        @test isfile(path)
    end

    @testset "timed stretch" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        s0 = PVA(0.0, 0.0, 0.0)
        sf = PVA(3.0, 0.0, 0.0)
        tr = solve_totg(s0, sf, lim)
        @test tr.feasible
        T0 = profile_duration(tr.profile)
        tr2 = solve_totg_timed(s0, sf, lim, T0 + 1.5; base = tr)
        @test tr2.feasible
        @test profile_duration(tr2.profile) ≈ T0 + 1.5 atol = 1e-9
        assert_reaches(tr2, sf; atol = 1e-4)
        @test_throws ArgumentError solve_totg_timed(s0, sf, lim, T0 - 0.1; base = tr)

        t1, p1, _, _, _ = sample_profile(tr.knots[1], tr.profile; dt = 0.02)
        t2, p2, _, _, _ = sample_profile(tr2.knots[1], tr2.profile; dt = 0.02)
        path = joinpath(PLOT_DIR, "totg_timed_stretch.png")
        plt = plot(t1, p1; label = "time-optimal", lw = 2.6, color = C_TEAL,
                   title = "Timed stretch · rest dwell", xlabel = "t [s]", ylabel = "p",
                   size = (960, 460))
        plot!(plt, t2, p2; label = "T0+1.5 dwell", lw = 2.4, ls = :dash, color = C_AMBER)
        style_axes!(plt)
        savefig(plt, path)
        @test isfile(path)
    end

    @testset "duration discretize + timed" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        s0 = PVA(0.0, 0.0, 0.0)
        sf = PVA(2.0, 0.0, 0.0)
        tr = solve_totg(s0, sf, lim)
        T0 = profile_duration(tr.profile)
        Td = duration_discretize(T0 + 0.001, 0.01)
        @test Td >= T0
        @test abs(Td / 0.01 - round(Td / 0.01)) < 1e-10
        trd = solve_totg_timed(s0, sf, lim, Td; base = tr, sync_mode = SyncWait)
        @test profile_duration(trd.profile) ≈ Td atol = 1e-9
    end

    @testset "multi-axis sync" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        starts = [PVA(0.0, 0.0, 0.0), PVA(0.0, 0.0, 0.0), PVA(0.0, 0.0, 0.0)]
        goals = [PVA(3.0, 0.0, 0.0), PVA(1.0, 0.0, 0.0), PVA(0.5, 0.0, 0.0)]
        lims = [lim, lim, lim]
        sr = synchronize_axes(starts, goals, lims; sync = true)
        @test isfinite(sr.duration)
        for tr in sr.trajectories
            @test tr.feasible
            @test profile_duration(tr.profile) ≈ sr.duration atol = 1e-8
        end
        assert_reaches(sr.trajectories[1], goals[1]; atol = 1e-4)
        assert_reaches(sr.trajectories[2], goals[2]; atol = 1e-4)
        assert_reaches(sr.trajectories[3], goals[3]; atol = 1e-4)

        path = joinpath(PLOT_DIR, "topico_sync_axes.png")
        save_sync_plot(path, sr; title = "3-axis SyncLimits catch-up")
        @test isfile(path)

        path_cmp = joinpath(PLOT_DIR, "sync_modes_compare.png")
        save_sync_mode_compare(path_cmp, starts[1:2], goals[1:2], lims[1:2])
        @test isfile(path_cmp)
    end

    @testset "sync mode none keeps independent durations" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        starts = [PVA(0.0, 0.0, 0.0), PVA(0.0, 0.0, 0.0)]
        goals = [PVA(3.0, 0.0, 0.0), PVA(0.5, 0.0, 0.0)]
        sr = synchronize_axes(starts, goals, [lim, lim]; sync = false)
        d1 = profile_duration(sr.trajectories[1].profile)
        d2 = profile_duration(sr.trajectories[2].profile)
        @test d1 > d2 + 0.1
    end

    @testset "topico driver" begin
        state = [
            0.0 0.0 0.0
            0.0 0.0 0.0
            0.0 0.0 0.0
        ]
        wp = zeros(3, 5, 1)
        wp[:, 1, 1] .= [3.0, 3.0, 0.0]
        ones_ = ones(3, 1)
        results, T_wp, samples = topico(
            state, wp, ones_, -ones_, 0.5 .* ones_, -0.5 .* ones_, ones_, -ones_;
            sync = true, ts_rollout = 0.05,
        )
        @test length(results) == 1
        @test all(isfinite, T_wp)
        @test results[1].duration ≈ maximum(T_wp[:, 1]) atol = 1e-8
        @test samples !== nothing
        @test !isempty(samples.t)
        @test samples.P[1][end] ≈ 3.0 atol = 5e-3
        @test samples.P[2][end] ≈ 3.0 atol = 5e-3
        @test samples.P[3][end] ≈ 0.0 atol = 5e-3

        path_xy = joinpath(PLOT_DIR, "topico_xy_path.png")
        save_xy_plot(path_xy, samples; title = "TOPICO XY · speed-colored")
        @test isfile(path_xy)

        path_pva = joinpath(PLOT_DIR, "topico_axis0_pva.png")
        tr0 = results[1].trajectories[1]
        t, p, v, a, j = sample_profile(tr0.knots[1], tr0.profile; dt = 0.05)
        save_pva_plot(path_pva, t, p, v, a, j; title_prefix = "TOPICO axis 1 (synced)",
                      phase_edges = phase_boundaries(tr0.profile))
        @test isfile(path_pva)
    end

    @testset "topico multi-waypoint + 3D" begin
        state = zeros(3, 3)
        wp = zeros(3, 5, 2)
        wp[:, 1, 1] .= [2.0, 1.0, 0.5]
        wp[:, 1, 2] .= [1.0, 2.5, 1.2]
        ones_ = ones(3, 2)
        results, T_wp, samples = topico(
            state, wp, ones_, -ones_, 0.6 .* ones_, -0.6 .* ones_, 1.5 .* ones_, -1.5 .* ones_;
            sync = true, sync_mode = SyncLimits, ts_rollout = 0.04,
        )
        @test length(results) == 2
        @test all(isfinite, T_wp)
        @test samples !== nothing
        @test samples.P[1][end] ≈ 1.0 atol = 2e-2
        @test samples.P[2][end] ≈ 2.5 atol = 2e-2
        @test samples.P[3][end] ≈ 1.2 atol = 2e-2

        path3 = joinpath(PLOT_DIR, "topico_xyz_path.png")
        save_xyz_path(path3, samples; title = "2-waypoint 3-DoF trajectory")
        @test isfile(path3)
    end

    @testset "sampling monotonic time" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        tr = solve_totg(PVA(0.0, 0.0, 0.0), PVA(2.0, 0.0, 0.0), lim)
        @test tr.feasible
        t, p, v, a, j = sample_profile(tr.knots[1], tr.profile; dt = 0.02)
        @test issorted(t)
        @test t[end] ≈ profile_duration(tr.profile) atol = 1e-9
        @test p[end] ≈ 2.0 atol = 5e-3
    end

    @testset "finite polynomial integration across scales" begin
        for T in (Float16, Float32, Float64)
            values = T.((1, 2, 3, 4, 0.5))
            result = step_pva(values...)
            reference = Float64[1 + 0.5*2 + 0.5^2*3/2 + 0.5^3*4/6,
                                2 + 0.5*3 + 0.5^2*4/2, 3 + 0.5*4]
            @test all(x -> x isa T, result)
            @test collect(result) ≈ reference rtol=20eps(T)
        end
        @test collect(step_pva(0., 1., 0., 0., 1e200)) ≈ [1e200, 1., 0.]
        @test collect(step_pva(0., 0., 1e-200, 0., 1e200)) ≈ [5e199, 1., 1e-200]
        @test collect(step_pva(0., 0., 0., 1e-300, 1e100)) ≈ [1/6, 5e-101, 1e-200]
        @test first(step_pva(0, 0, 1, 0, 4_000_000_000)) ≈ 8e18
        @test first(step_pva(0., 0., 1e200, 0., 1e-200)) ≈ 5e-201
    end

    @testset "at_time query" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        s0 = PVA(0.0, 0.0, 0.0)
        tr = solve_totg(s0, PVA(2.0, 0.0, 0.0), lim)
        @test tr.feasible
        s_mid, _ = at_time(s0, tr.profile, profile_duration(tr.profile) / 2)
        @test isfinite(s_mid.p)
        s_end, _ = at_time(s0, tr.profile, profile_duration(tr.profile))
        @test s_end.p ≈ 2.0 atol = 1e-4
        @test s_end.v ≈ 0.0 atol = 1e-4
        # clamp beyond duration
        s_over, _ = at_time(s0, tr.profile, profile_duration(tr.profile) + 10)
        @test s_over.p ≈ s_end.p atol = 1e-9
        @test at_time(s0, tr.profile, Inf)[1].p == s_end.p
        @test at_time(s0, tr.profile, -Inf)[1] == s0
        @test_throws ArgumentError at_time(s0, tr.profile, NaN)
        zero_first = Profile([0., 1.], [1e12, 0.])
        state, jerk = at_time(s0, zero_first, 5e-13)
        @test state == s0
        @test jerk == 0
        tiny_first = Profile([1e-13, 1.], [1e12, 0.])
        state, jerk = at_time(s0, tiny_first, 5e-13)
        @test state.a ≈ 0.1
        @test jerk == 0
        empty_duration = Profile([0., 0.], [1e12, -1e12])
        @test at_time(s0, empty_duration, 1.) == (s0, 0.)
        for invalid_dt in (Inf, NaN, -Inf, 0.)
            @test_throws ArgumentError sample_profile(s0, zero_first; dt=invalid_dt)
        end
    end

    @testset "SyncWait requires a physical hold" begin
        limits = Limits(2., -2., 1., -1., 1., -1.)
        moving = PVA(0., 1., 0.)
        profile = Profile([1.], [0.])
        base = TrajectoryResult(profile, integrate_profile(moving, profile), 0, 1, true)
        result = solve_totg_timed(moving, base.knots[end], limits, 2.;
                                  base=base, sync_mode=SyncWait)
        @test !result.feasible
        @test result.knots[end] == base.knots[end]
        @test profile.times == [1.]
        @test solve_totg_timed(moving, base.knots[end], limits, 1.;
                               base=base, sync_mode=SyncWait).feasible
        stationary = PVA(1., 0., 0.)
        hold = TrajectoryResult(profile, integrate_profile(stationary, profile), 0, 1, true)
        result = solve_totg_timed(stationary, stationary, limits, 2.; base=hold, sync_mode=SyncWait)
        @test result.feasible
        @test result.knots[end] == stationary
        @test profile_duration(result.profile) == 2
        near_rest = PVA(0., 1e-9, 0.)
        near_base = TrajectoryResult(profile, integrate_profile(near_rest, profile), 0, 1, true)
        @test !solve_totg_timed(near_rest, near_base.knots[end], limits, 1e6;
                                base=near_base, sync_mode=SyncWait).feasible
        global_near_rest = PVA(1e9, 1e-9, 0.)
        global_base = TrajectoryResult(profile, integrate_profile(global_near_rest, profile), 0, 1, true)
        @test !solve_totg_timed(global_near_rest, global_base.knots[end], limits, 1e9;
                                base=global_base, sync_mode=SyncWait).feasible
        starts = [moving, moving]
        goals = [PVA(1., 1., 0.), PVA(2., 1., 0.)]
        synchronized = synchronize_axes(starts, goals, [limits, limits]; sync_mode=SyncWait)
        @test isnan(synchronized.duration)
        @test any(tr -> !tr.feasible, synchronized.trajectories)
        for (tr, goal) in zip(synchronized.trajectories, goals)
            tr.feasible && @test maximum(endpoint_error(tr, goal)) <= 1e-5
        end
        @test_throws ArgumentError solve_totg_timed(stationary, stationary, limits, Inf;
                                                   base=hold, sync_mode=SyncWait)
    end

    @testset "cut_segments_to_time + evaluate_segments" begin
        times = [[1.0, 1.0, 1.0], [2.0, 2.0]]
        jerks = [[1.0, 0.0, -1.0], [0.5, -0.5]]
        t_cut, j_cut = cut_segments_to_time(times, jerks, [1.5, 3.0])
        @test sum(t_cut[1]) ≈ 1.5 atol = 1e-12
        @test sum(t_cut[2]) ≈ 3.0 atol = 1e-12
        P, V, A = evaluate_segments(
            [1.0 1.0; 0.5 0.5],
            [1.0 -1.0; 0.0 0.0],
            [0.0, 0.0], [0.0, 1.0], [0.0, 0.0],
        )
        @test size(P) == (2, 2)
        @test V[2, 2] ≈ 1.0
    end

    @testset "brake_to_feasible" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 2.0, -2.0)
        s_bad = PVA(0.0, 0.0, 0.9)
        @test feasibility_code(s_bad.v, s_bad.a, lim) != 0x00
        br, s_ok = brake_to_feasible(s_bad, lim)
        @test profile_duration(br) > 0
        @test feasibility_code(s_ok.v, s_ok.a, lim) == 0x00

        tr = solve_totg(s_bad, PVA(1.0, 0.0, 0.0), lim; brake = true)
        @test tr.feasible
        assert_reaches(tr, PVA(1.0, 0.0, 0.0); atol = 5e-3)

        path = joinpath(PLOT_DIR, "totg_brake_overlay.png")
        save_brake_overlay(path, s_bad, lim, tr)
        @test isfile(path)
    end

    @testset "partial target (free velocity)" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        s0 = PVA(0.0, 0.0, 0.0)
        tr = solve_totg(s0, PVA(2.0, NaN, 0.0), lim)
        @test tr.feasible
        @test isapprox(tr.knots[end].p, 2.0; atol = 5e-3)
        @test isapprox(tr.knots[end].a, 0.0; atol = 5e-3)
    end

    @testset "partial target free accel defaults to 0" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        tr = solve_totg(PVA(0.0, 0.0, 0.0), PVA(1.5, 0.0, NaN), lim)
        @test tr.feasible
        @test abs(tr.knots[end].a) < 5e-3
    end

    @testset "SyncLimits timed stretch (nonzero vf)" begin
        lim = Limits(30.0, 0.0, 5.0, -5.0, 8.0, -8.0)
        s0 = PVA(0.0, 11.0, 0.0)
        sf = PVA(60.0, 15.0, 0.0)
        tr = solve_totg(s0, sf, lim)
        @test tr.feasible
        T0 = profile_duration(tr.profile)
        Tt = T0 + 0.8
        tr2 = solve_totg_timed(s0, sf, lim, Tt; base = tr, sync_mode = SyncLimits)
        @test tr2.feasible
        assert_reaches(tr2, sf; atol = 5e-3)
        @test profile_duration(tr2.profile) >= T0 - 1e-9
        @test profile_duration(tr2.profile) <= Tt + 0.5

        t1, p1, _, _, _ = sample_profile(tr.knots[1], tr.profile; dt = 0.05)
        t2, p2, _, _, _ = sample_profile(tr2.knots[1], tr2.profile; dt = 0.05)
        path = joinpath(PLOT_DIR, "totg_sync_limits.png")
        plt = plot(t1, p1; label = "time-optimal", lw = 2.6, color = C_TEAL,
                   title = "SyncLimits · endpoint preserved", xlabel = "t [s]", ylabel = "p",
                   size = (960, 460))
        plot!(plt, t2, p2; label = "SyncLimits timed", lw = 2.4, ls = :dash, color = C_AMBER)
        style_axes!(plt)
        savefig(plt, path)
        @test isfile(path)
    end

    include("test_motion.jl")
    include("test_axis_sync.jl")
    include("test_timing.jl")
    include("test_brake.jl")
    include("test_evaluation.jl")
    include("test_motion_metrics.jl")
    include("test_position_extrema.jl")
    include("test_closest_approach.jl")
    include("test_jerk_basis.jl")
    include("test_plateau.jl")
    include("test_free_endpoint.jl")
    include("test_free_acceleration.jl")
    include("test_fixed_limits.jl")

    @testset "closed-form rest-to-rest" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        s0 = PVA(0.0, 0.0, 0.0)
        sf = PVA(5.0, 0.0, 0.0)
        tr = solve_rest_to_rest_analytic(s0, sf, lim)
        @test tr.feasible
        assert_reaches(tr, sf; atol = 5e-4)
        tr2 = solve_totg(s0, sf, lim)
        @test tr2.feasible
        assert_reaches(tr2, sf; atol = 5e-4)
    end

    @testset "phase sync straight line" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        starts = [PVA(0.0, 0.0, 0.0), PVA(0.0, 0.0, 0.0)]
        goals = [PVA(4.0, 0.0, 0.0), PVA(2.0, 0.0, 0.0)]
        sr = synchronize_phase(starts, goals, [lim, lim])
        @test isfinite(sr.duration)
        @test all(tr -> tr.feasible, sr.trajectories)
        assert_reaches(sr.trajectories[1], goals[1]; atol = 5e-3)
        assert_reaches(sr.trajectories[2], goals[2]; atol = 5e-3)
        t, p1, _, _, _ = sample_profile(sr.trajectories[1].knots[1], sr.trajectories[1].profile; dt = 0.05)
        _, p2, _, _, _ = sample_profile(sr.trajectories[2].knots[1], sr.trajectories[2].profile; dt = 0.05)
        n = min(length(p1), length(p2))
        for i in 2:(n - 1)
            if abs(p1[i]) > 1e-3
                @test p2[i] / p1[i] ≈ 0.5 atol = 0.05
            end
        end
        path = joinpath(PLOT_DIR, "topico_phase_sync.png")
        plt = plot(p1, p2; xlabel = "x", ylabel = "y", label = "phase path",
                   aspect_ratio = :equal, lw = 3, color = C_TEAL,
                   title = "Phase sync · straight line", size = (720, 560))
        plot!(plt, [0.0, 4.0], [0.0, 2.0]; ls = :dash, label = "ideal", color = C_AMBER, lw = 2)
        scatter!(plt, [0.0], [0.0]; color = C_LIME, markersize = 9, label = "start")
        scatter!(plt, [4.0], [2.0]; color = C_ROSE, markersize = 9, label = "goal")
        style_axes!(plt)
        savefig(plt, path)
        @test isfile(path)
    end

    @testset "order reduction Inf jerk" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, Inf, -Inf)
        tr = solve_totg(PVA(0.0, 0.0, 0.0), PVA(2.0, 0.0, 0.0), lim)
        @test tr.feasible
        assert_reaches(tr, PVA(2.0, 0.0, 0.0); atol = 5e-3)
        t, p, v, a, j = sample_profile(PVA(0.0, 0.0, 0.0), tr.profile; dt = 0.01)
        path = joinpath(PLOT_DIR, "totg_order2.png")
        save_pva_plot(path, t, p, v, a, j; title_prefix = "Order-2 reduction  J=∞",
                      lim = Limits(1.0, -1.0, 0.5, -0.5, 1e6, -1e6))
        @test isfile(path)
    end

    @testset "intercept dynamic waypoint" begin
        lim = Limits(2.0, -2.0, 1.0, -1.0, 2.0, -2.0)
        s0 = PVA(0.0, 0.0, 0.0)
        tr, t★ = solve_intercept(s0, 1.0, 0.3, 0.0, lim; t_hi = 20.0)
        @test tr !== nothing
        @test tr.feasible
        @test t★ > 0
        @test profile_duration(tr.profile) <= t★ + 1e-5

        path = joinpath(PLOT_DIR, "totg_intercept.png")
        save_intercept_plot(path, s0, tr, t★, 1.0, 0.3, 0.0)
        @test isfile(path)
    end

    @testset "intercept with waypoint acceleration" begin
        lim = Limits(3.0, -3.0, 2.0, -2.0, 4.0, -4.0)
        s0 = PVA(0.0, 0.0, 0.0)
        tr, t★ = solve_intercept(s0, 0.5, 0.1, 0.05, lim; t_hi = 30.0)
        @test tr !== nothing && tr.feasible
        @test t★ > 0
    end

    @testset "random stress rest-to-rest ≥98%" begin
        n_ok, n_tot, worst = stress_random_totg(300; seed = 42, general = false)
        @test n_ok / n_tot >= 0.98
        @test worst < 0.05
    end

    @testset "random stress general ≥99%" begin
        # Before negative moves pinned their mirrored faces: 105/150 and 256/400.
        n_ok, n_tot, worst = stress_random_totg(150; seed = 7, general = true)
        @test n_ok / n_tot >= 0.99
        @test worst < 1e-6
        n_ok, n_tot, worst = stress_random_totg(400; seed = 11, general = true)
        @test n_ok / n_tot >= 0.99
        @test worst < 1e-6
    end

    @testset "negative moves pin the mirrored limit faces" begin
        # Polarity −1 mirrors the jerk program, so its first ramp saturates
        # a_min, the second a_max and the cruise sits at v_min. The case
        # residuals used to pin a_max / a_min / v_max regardless, which only
        # the no-saturation case could satisfy: this mirror image of a 6.27 s
        # move took 7.80 s.
        lim = Limits(1.0, -1.0, 1.0, -1.0, 2.0, -2.0)
        fwd = solve_totg(PVA(0.0, 0.2, 0.0), PVA(5.0, 0.0, 0.0), lim)
        bwd = solve_totg(PVA(0.0, -0.2, 0.0), PVA(-5.0, 0.0, 0.0), lim)
        assert_reaches(fwd, PVA(5.0, 0.0, 0.0); atol = 1e-6)
        assert_reaches(bwd, PVA(-5.0, 0.0, 0.0); atol = 1e-6)
        assert_within_limits(bwd, lim; tol = 1e-6)
        @test profile_duration(bwd.profile) ≈ profile_duration(fwd.profile) atol = 1e-6
        @test profile_duration(bwd.profile) ≈ 6.27 atol = 1e-6
        tr, res = JuliaFunTraj.newton_solve_case(PVA(0.0, -0.2, 0.0), PVA(-5.0, 0.0, 0.0), lim, 1, -1)
        @test tr.feasible
        @test res < 1e-9
        @test tr.knots[2].a ≈ lim.a_min atol = 1e-9
        @test tr.knots[4].v ≈ lim.v_min atol = 1e-9
        @test tr.knots[6].a ≈ lim.a_max atol = 1e-9
    end

    @testset "Newton residuals and Jacobian" begin
        lim = Limits(1.5, -1.1, 0.9, -0.7, 2.5, -1.8)
        s0, sf = PVA(0.3, 0.2, -0.1), PVA(-1.4, -0.3, 0.0)
        times = [0.31, 0.47, 0.22, 0.83, 0.29, 0.41, 0.37]
        for pol in (1, -1), case in 1:8
            jerks = JuliaFunTraj.jerk_program(pol, lim)
            # The allocation-free residuals step the knots exactly like
            # integrate_profile: compare bit for bit.
            knots = integrate_profile(s0, Profile(times, jerks))
            expected = (knots[end].p - sf.p, knots[end].v - sf.v, knots[end].a - sf.a,
                        knots[4].a, JuliaFunTraj.case_residuals(case, knots, times, lim, pol)...)
            @test JuliaFunTraj.profile_residuals(times, s0, sf, lim, case, jerks) === expected
            J = Matrix{Float64}(undef, 7, 7)
            Jfd = similar(J)
            r = JuliaFunTraj.analytic_jacobian!(J, copy(times), s0, sf, lim, case, jerks)
            JuliaFunTraj.fd_jacobian!(Jfd, copy(times), s0, sf, lim, case, jerks)
            @test r === expected
            @test isapprox(J, Jfd; rtol = 1e-4, atol = 1e-4)
        end
    end

    @testset "timed solves report only exact durations as feasible" begin
        # SyncPhase scaled phase times but kept the jerks, so this 8 s rest move
        # stretched to 12 s ended at p = 33.75 while reporting feasible.
        lim = Limits(2.0, -2.0, 1.0, -1.0, 1.0, -1.0)
        s0, sf = PVA(0.0, 0.0, 0.0), PVA(10.0, 0.0, 0.0)
        T0 = profile_duration(solve_totg(s0, sf, lim).profile)
        tr = solve_totg_timed(s0, sf, lim, 1.5T0; sync_mode = SyncPhase)
        @test profile_duration(tr.profile) ≈ 1.5T0
        assert_reaches(tr, sf; atol = 1e-9)
        assert_within_limits(tr, lim; tol = 1e-9)
        # A moving start cannot keep its path under a pure time scale.
        moving = PVA(0.0, 0.5, 0.0)
        Tm = 1.5 * profile_duration(solve_totg(moving, sf, lim).profile)
        trm = solve_totg_timed(moving, sf, lim, Tm; sync_mode = SyncPhase)
        @test !trm.feasible || maximum(endpoint_error(trm, sf)) <= 1e-6
        # SyncLimits: targets inside a blocked duration interval used to return
        # a shorter profile (2.04 s for 2.21 s) still flagged feasible.
        lim2 = Limits(3.9, -3.9, 0.85, -0.85, 19.0, -19.0)
        s1, s2 = PVA(0.0, 0.85, 0.0), PVA(0.97, 0.1, 0.0)
        for Tt in (1.62305, 2.21325, 2.6559, 2.951)
            trl = solve_totg_timed(s1, s2, lim2, Tt; sync_mode = SyncLimits)
            err = endpoint_error(trl, s2)
            @test !trl.feasible ||
                  (abs(profile_duration(trl.profile) - Tt) <= 1e-6 * Tt && max(err...) <= 1e-6)
        end
        @test solve_totg_timed(s1, s2, lim2, 1.62305; sync_mode = SyncLimits).feasible
        @test solve_totg_timed(s1, s2, lim2, 2.951; sync_mode = SyncLimits).feasible
    end

    @testset "interception arrives together with the waypoint" begin
        # The bisection used to return the time-optimal profile to the waypoint's
        # position at t★ even when that profile ends early: here 0.77 s and
        # 0.16 s for t★ = 2.69 s and 4.66 s, i.e. before the waypoint arrives.
        cases = (((2.0, 3.0, 15.0), -1.0, -2.0, 0.7, 1.400314),
                 ((1.25, 2.25, 7.5), 0.45, -2.25, 0.5, 2.337301),
                 ((3.8, 1.9, 3.0), 1.0, -1.2, 0.8, 2.492955))
        for ((vmax, amax, jmax), v0, pw, vw, expected) in cases
            lim = Limits(vmax, -vmax, amax, -amax, jmax, -jmax)
            tr, t★ = solve_intercept(PVA(0.0, v0, 0.0), pw, vw, 0.0, lim)
            if expected !== nothing
                @test tr !== nothing
                @test t★ ≈ expected atol = 1e-5
            end
            # Never report an interception that is not one.
            @test tr === nothing || (tr.feasible &&
                abs(profile_duration(tr.profile) - t★) <= 1e-6 * max(1, t★) &&
                abs(tr.knots[end].p - (pw + vw * t★)) <= 1e-5 &&
                abs(tr.knots[end].v - vw) <= 1e-6)
        end
    end

    @testset "safe_newton_root + duration_discretize" begin
        r = safe_newton_root(x -> x^3 - 2x - 5, 1.0, 3.0)
        @test abs(r^3 - 2r - 5) < 1e-10
        @test duration_discretize(1.01, 0.01) ≈ 1.01
        @test duration_discretize(1.001, 0.01) ≈ 1.01
        @test duration_discretize(0.0, 0.01) ≈ 0.0
        @test_throws ArgumentError duration_discretize(-1.0, 0.01)
        @test_throws ArgumentError safe_newton_root(x -> x^2 + 1, -1.0, 1.0)
    end

    @testset "blocked_duration_intervals rest" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        gaps = blocked_duration_intervals(PVA(0.0, 0.0, 0.0), PVA(2.0, 0.0, 0.0), lim)
        @test isempty(gaps)
    end

    @testset "scale_limits helper" begin
        lim = Limits(2.0, -1.0, 1.0, -0.5, 3.0, -2.0)
        lim2 = scale_limits(lim, 0.5, 0.5, 0.5)
        @test lim2.v_max ≈ 1.0
        @test lim2.v_min ≈ -0.5
        @test lim2.j_max ≈ 1.5
        @test_throws ArgumentError scale_limits(lim, 0.0, 1.0, 1.0)
    end

    @testset "max_v_from_a / max_a_from_v" begin
        @test max_v_from_a(1.0, 0.0, 2.0) ≈ 0.25
        @test max_a_from_v(0.0, 2.0, 2.0) ≈ sqrt(8.0)
        @test isnan(max_a_from_v(0.0, -1.0, 2.0))
    end

    @testset "gallery dashboard" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        tr = solve_totg(PVA(0.0, 0.0, 0.0), PVA(3.0, 0.0, 0.0), lim)
        t, p, v, a, j = sample_profile(tr.knots[1], tr.profile; dt = 0.02)
        tj, jj = jerk_stairs(t, j)
        p1 = plot(t, p; lw = 2, color = C_SKY, label = false, ylabel = "p")
        p2 = plot(t, v; lw = 2, color = C_TEAL, label = false, ylabel = "v")
        p3 = plot(t, a; lw = 2, color = C_AMBER, label = false, ylabel = "a")
        p4 = plot(tj, jj; lw = 2, color = C_ROSE, label = false, ylabel = "j", xlabel = "t")
        path = joinpath(PLOT_DIR, "gallery_dashboard.png")
        save_gallery(path; pairs = [
            ("position", p1),
            ("velocity", p2),
            ("acceleration", p3),
            ("jerk", p4),
        ])
        @test isfile(path)
    end
end

println("JuliaFunTraj tests finished.")
println("Plots written to: ", PLOT_DIR)
for f in sort(readdir(PLOT_DIR))
    println("  - ", f)
end
