include("traj_final.jl")
using .JuliaFunTraj
using Test
using Plots

const ATOL = 1e-5
const PLOT_DIR = joinpath(@__DIR__, "plots")

function assert_reaches(tr::TrajectoryResult, sf::PVA; atol = ATOL)
    @test tr.feasible
    sN = tr.knots[end]
    @test isapprox(sN.p, sf.p; atol)
    @test isapprox(sN.v, sf.v; atol)
    @test isapprox(sN.a, sf.a; atol)
    @test all(t -> t >= -1e-12, tr.profile.times)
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

function save_pva_plot(path, t, p, v, a, j; title_prefix::AbstractString)
    tj, jj = jerk_stairs(t, j)
    p_j = plot(tj, jj; label = "jerk", ylabel = "j", legend = :topright, title = title_prefix)
    p_a = plot(t, a; label = "acc", ylabel = "a", legend = false)
    p_v = plot(t, v; label = "vel", ylabel = "v", legend = false)
    p_p = plot(t, p; label = "pos", ylabel = "p", xlabel = "t", legend = false)
    plt = plot(p_j, p_a, p_v, p_p; layout = (4, 1), size = (900, 900), margin = 4Plots.mm)
    savefig(plt, path)
    return path
end

function save_sync_plot(path, sr::SyncResult; dt = 0.02)
    n = length(sr.trajectories)
    colors = palette(:tab10, n)
    plt_p = plot(; title = "synced positions", ylabel = "p", legend = :topleft)
    plt_v = plot(; title = "synced velocities", ylabel = "v", legend = false)
    plt_a = plot(; title = "synced accelerations", ylabel = "a", xlabel = "t", legend = false)
    for i in 1:n
        tr = sr.trajectories[i]
        t, p, v, a, _ = sample_profile(tr.knots[1], tr.profile; dt = dt)
        plot!(plt_p, t, p; label = "axis $i", color = colors[i], lw = 2)
        plot!(plt_v, t, v; label = false, color = colors[i], lw = 2)
        plot!(plt_a, t, a; label = false, color = colors[i], lw = 2)
    end
    vline!(plt_p, [sr.duration]; label = "T_sync", ls = :dash, color = :black)
    vline!(plt_v, [sr.duration]; label = false, ls = :dash, color = :black)
    vline!(plt_a, [sr.duration]; label = false, ls = :dash, color = :black)
    plt = plot(plt_p, plt_v, plt_a; layout = (3, 1), size = (900, 800), margin = 4Plots.mm)
    savefig(plt, path)
    return path
end

function save_xy_plot(path, samples)
    plt = plot(
        samples.P[1],
        samples.P[2];
        xlabel = "x",
        ylabel = "y",
        label = "path",
        aspect_ratio = :equal,
        lw = 2,
        title = "TOPICO XY path",
        size = (700, 700),
    )
    scatter!(plt, [samples.P[1][1]], [samples.P[2][1]]; label = "start", markersize = 6)
    scatter!(plt, [samples.P[1][end]], [samples.P[2][end]]; label = "end", markersize = 6)
    savefig(plt, path)
    return path
end

@testset "JuliaFunTraj" begin
    mkpath(PLOT_DIR)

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
    end

    @testset "TOTG rest-to-rest" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        s0 = PVA(0.0, 0.0, 0.0)
        sf = PVA(5.0, 0.0, 0.0)
        tr = solve_totg(s0, sf, lim)
        assert_reaches(tr, sf)
        @test profile_duration(tr.profile) > 0
        for s in tr.knots
            @test lim.v_min - 1e-5 <= s.v <= lim.v_max + 1e-5
            @test lim.a_min - 1e-5 <= s.a <= lim.a_max + 1e-5
        end

        t, p, v, a, j = sample_profile(tr.knots[1], tr.profile; dt = 0.02)
        path = joinpath(PLOT_DIR, "totg_rest_to_rest.png")
        save_pva_plot(path, t, p, v, a, j; title_prefix = "TOTG rest→rest (p: 0→5)")
        @test isfile(path)
    end

    @testset "TOTG nonzero terminal velocity" begin
        lim = Limits(30.0, 0.0, 5.0, -5.0, 8.0, -8.0)
        s0 = PVA(0.0, 11.0, 0.0)
        sf = PVA(60.0, 15.0, 0.0)
        tr = solve_totg(s0, sf, lim)
        assert_reaches(tr, sf; atol = 5e-4)

        t, p, v, a, j = sample_profile(tr.knots[1], tr.profile; dt = 0.05)
        path = joinpath(PLOT_DIR, "totg_nonzero_vf.png")
        save_pva_plot(path, t, p, v, a, j; title_prefix = "TOTG v: 11→15, p: 0→60")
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
        save_pva_plot(path, t, p, v, a, j; title_prefix = "TOTG short move (p: 0→0.2)")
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
        plt = plot(
            t1,
            p1;
            label = "time-optimal",
            lw = 2,
            title = "Timed stretch (rest endpoint dwell)",
            xlabel = "t",
            ylabel = "p",
            size = (900, 450),
        )
        plot!(plt, t2, p2; label = "T₀ + 1.5 dwell", lw = 2, ls = :dash)
        savefig(plt, path)
        @test isfile(path)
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
        save_sync_plot(path, sr)
        @test isfile(path)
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
            state,
            wp,
            ones_,
            -ones_,
            0.5 .* ones_,
            -0.5 .* ones_,
            ones_,
            -ones_;
            sync = true,
            ts_rollout = 0.05,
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
        save_xy_plot(path_xy, samples)
        @test isfile(path_xy)

        path_pva = joinpath(PLOT_DIR, "topico_axis0_pva.png")
        # rebuild axis-0 sample from synced result for jerk stairs
        tr0 = results[1].trajectories[1]
        t, p, v, a, j = sample_profile(tr0.knots[1], tr0.profile; dt = 0.05)
        save_pva_plot(path_pva, t, p, v, a, j; title_prefix = "TOPICO axis 1 (synced)")
        @test isfile(path_pva)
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
    end

    @testset "brake_to_feasible" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 2.0, -2.0)
        s_bad = PVA(0.0, 0.0, 0.9)  # a > a_max
        @test feasibility_code(s_bad.v, s_bad.a, lim) != 0x00
        br, s_ok = brake_to_feasible(s_bad, lim)
        @test profile_duration(br) > 0
        @test feasibility_code(s_ok.v, s_ok.a, lim) == 0x00

        # Full solve with brake prepended should still reach a rest target.
        tr = solve_totg(s_bad, PVA(1.0, 0.0, 0.0), lim; brake = true)
        @test tr.feasible
        assert_reaches(tr, PVA(1.0, 0.0, 0.0); atol = 5e-3)
    end

    @testset "partial target (free velocity)" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        s0 = PVA(0.0, 0.0, 0.0)
        # NaN velocity = TopiCo free DoF
        tr = solve_totg(s0, PVA(2.0, NaN, 0.0), lim)
        @test tr.feasible
        @test isapprox(tr.knots[end].p, 2.0; atol = 5e-3)
        @test isapprox(tr.knots[end].a, 0.0; atol = 5e-3)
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
        # Endpoint must be preserved under limit-scaling sync (unlike SyncPhase).
        assert_reaches(tr2, sf; atol = 5e-3)
        @test profile_duration(tr2.profile) >= T0 - 1e-9
        # Duration should be close to target (dwell pad or limit match).
        @test profile_duration(tr2.profile) <= Tt + 0.5

        t1, p1, _, _, _ = sample_profile(tr.knots[1], tr.profile; dt = 0.05)
        t2, p2, _, _, _ = sample_profile(tr2.knots[1], tr2.profile; dt = 0.05)
        path = joinpath(PLOT_DIR, "totg_sync_limits.png")
        plt = plot(
            t1, p1;
            label = "time-optimal",
            lw = 2,
            title = "SyncLimits (nonzero vf, endpoint preserved)",
            xlabel = "t",
            ylabel = "p",
            size = (900, 450),
        )
        plot!(plt, t2, p2; label = "SyncLimits timed", lw = 2, ls = :dash)
        savefig(plt, path)
        @test isfile(path)
    end

    @testset "closed-form rest-to-rest" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        s0 = PVA(0.0, 0.0, 0.0)
        sf = PVA(5.0, 0.0, 0.0)
        tr = solve_rest_to_rest_analytic(s0, sf, lim)
        @test tr.feasible
        assert_reaches(tr, sf; atol = 5e-4)
        # solve_totg should prefer analytic path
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
        # Straight-line: p2/p1 ≈ 2/4 along samples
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
                   aspect_ratio = :equal, lw = 2, title = "Phase sync (straight line)",
                   size = (700, 500))
        plot!(plt, [0.0, 4.0], [0.0, 2.0]; ls = :dash, label = "ideal line", color = :black)
        savefig(plt, path)
        @test isfile(path)
    end

    @testset "order reduction Inf jerk" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, Inf, -Inf)
        tr = solve_totg(PVA(0.0, 0.0, 0.0), PVA(2.0, 0.0, 0.0), lim)
        @test tr.feasible
        assert_reaches(tr, PVA(2.0, 0.0, 0.0); atol = 5e-3)
    end

    @testset "intercept dynamic waypoint" begin
        lim = Limits(2.0, -2.0, 1.0, -1.0, 2.0, -2.0)
        s0 = PVA(0.0, 0.0, 0.0)
        # Target drifting +0.3 m/s from p=1
        tr, t★ = solve_intercept(s0, 1.0, 0.3, 0.0, lim; t_hi = 20.0)
        @test tr !== nothing
        @test tr.feasible
        @test t★ > 0
        @test profile_duration(tr.profile) <= t★ + 1e-5
    end

    @testset "random stress rest-to-rest ≥98%" begin
        n_ok, n_tot, worst = stress_random_totg(300; seed = 42, general = false)
        @test n_ok / n_tot >= 0.98
        @test worst < 0.05
    end

    @testset "random stress general ≥65%" begin
        n_ok, n_tot, worst = stress_random_totg(150; seed = 7, general = true)
        @test n_ok / n_tot >= 0.65
        @test worst < 0.05
    end

    @testset "safe_newton_root + duration_discretize" begin
        r = safe_newton_root(x -> x^3 - 2x - 5, 1.0, 3.0)
        @test abs(r^3 - 2r - 5) < 1e-10
        @test duration_discretize(1.01, 0.01) ≈ 1.01
        @test duration_discretize(1.001, 0.01) ≈ 1.01
        @test duration_discretize(0.0, 0.01) ≈ 0.0
    end

    @testset "blocked_duration_intervals rest" begin
        lim = Limits(1.0, -1.0, 0.5, -0.5, 1.0, -1.0)
        gaps = blocked_duration_intervals(PVA(0.0, 0.0, 0.0), PVA(2.0, 0.0, 0.0), lim)
        # Rest endpoint: dwell ⇒ no blocked gaps on the grid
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
end

println("JuliaFunTraj tests finished.")
println("Plots written to: ", PLOT_DIR)
for f in sort(readdir(PLOT_DIR))
    println("  - ", f)
end
