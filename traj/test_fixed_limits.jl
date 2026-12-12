@testset "Exact authority and forbidden direction" begin
    z = PVA(0., 0., 0.)
    for cap in ((0.,0.,0.,0.), (0.,0.,1.,-1.), (1.,-1.,0.,0.))
        lim = Limits(cap..., 1., -1.)
        for p in (0.1, -0.1, 1e-14)
            @test !solve_totg(z, PVA(p, 0., 0.), lim).feasible
            @test !solve_totg(z, PVA(p, NaN, NaN), lim).feasible
        end
        @test solve_totg(z, z, lim).feasible
        hold = solve_totg_timed(z, z, lim, 2.)
        @test hold.feasible && profile_duration(hold.profile) == 2
        @test within_limits(hold, lim)
    end
    for dir in (-1, 1), a in (1e-9, 1e-15)
        lim = Limits(dir > 0 ? 1. : 0., dir > 0 ? 0. : -1., a, -a, 1., -1.)
        @test !solve_totg(z, PVA(-dir, 0., 0.), lim; brake=false).feasible
    end
    s = PVA(0., 1.5e-8, 0.)
    lim = Limits(2e-8, 1e-8, 1e-9, -1e-9, 1., -1.)
    @test !solve_totg(s, PVA(-1., s.v, 0.), lim; brake=false).feasible
end

@testset "Locked axes still admit their exact motion" begin
    for T in (Float32, Float64), dir in (-1, 1)
        s = PVA(T(1), T(dir*0.5), T(0))
        g = PVA(T(1+dir), s.v, T(0))
        for lim in (Limits(.5dir, .5dir, 1., -1., 2., -2.),
                    Limits(2., -2., 0., 0., Inf, -Inf))
            tr = solve_totg(s, g, lim)
            @test tr.feasible && within_limits(tr, lim)
            @test profile_duration(tr.profile) == 2
            @test maximum(endpoint_error(tr, g)) == 0
            @test all(iszero, tr.profile.jerks)
            @test !solve_totg_timed(s, g, lim, 3.; base=tr).feasible
        end
    end
    # The same position occurs on both sides of a velocity reversal.
    lim = Limits(4., -4., 1., 1., 2., -2.)
    s = PVA(0., -2., 1.)
    for (v, t) in ((NaN, 1.), (-1., 1.), (1., 3.))
        goal = PVA(-1.5, v, NaN)
        tr = solve_totg(s, goal, lim)
        @test tr.feasible && within_limits(tr, lim)
        @test profile_duration(tr.profile) == t
        @test tr.knots[end].p == goal.p
    end
    later = solve_totg_timed(s, PVA(-1.5, NaN, NaN), lim, 3.)
    @test later.feasible && last(later.knots).v == 1.
    @test !solve_totg(s, PVA(-1.5, 1., 0.), lim).feasible
    @test !solve_totg(s, PVA(-3., NaN, NaN), lim).feasible
end

@testset "Budgeted sampling and waypoint failure propagation" begin
    z = PVA(0., 0., 0.)
    profile = Profile([0.25,0.,0.5], [1.,0.,-1.])
    # 1 initial + 2 + 1 zero-duration knot + 4 subdivisions.
    @test length(first(sample_profile(z, profile; dt=0.125, max_samples=8))) == 8
    @test_throws ArgumentError sample_profile(z, profile; dt=0.125, max_samples=7)
    @test_throws ArgumentError sample_profile(z, profile; dt=1e-300, max_samples=10)
    for bad in (0, -1, true)
        @test_throws ArgumentError sample_profile(z, profile; max_samples=bad)
    end
    wp = zeros(2, 5, 2)
    wp[:,1,1] = [0.5, 0.2]
    wp[:,1,2] = [1., -0.1]
    m = ones(2,2)
    args = (zeros(2,3), wp, m, -m, m, -m, m, -m)
    _, _, samples = topico(args...; ts_rollout=0.1)
    n = length(samples.t)
    _, _, bounded = topico(args...; ts_rollout=0.1, max_samples=n)
    @test bounded == samples
    @test_throws ArgumentError topico(args...; ts_rollout=0.1, max_samples=n-1)
    @test_throws ArgumentError topico(args...; ts_rollout=1e-250, max_samples=100)
    @test last(topico(args...; ts_rollout=0, max_samples=1)) === nothing
    @test last(topico(zeros(2,3), zero(wp), m, -m, m, -m, m, -m; max_samples=1)).t == [0.]
    locked = zero(m)
    segments, durations, skipped = topico(zeros(2,3), wp, locked, locked,
                                          locked, locked, m, -m; max_samples=2)
    @test all(r -> isnan(r.duration), segments)
    @test all(isnan, durations)
    @test skipped === nothing
end

@testset "Small nonzero boxes preserve actual motion authority" begin
    for speed in (1e-3, 1e-6, 1e-8, 1e-11), a in (1., 1e-3, 1e-9, 1e-15),
        (entry, exit) in ((0.,0.), (0.25,0.25), (0.9,0.9), (0.25, 0.5)), dir in (-1, 1)
        lim = Limits(speed, -speed, a, -a, 1., -1.)
        s = PVA(0., dir*entry*speed, 0.)
        g = PVA(dir, dir*exit*speed, 0.)
        # Even constant limiting acceleration cannot make this velocity
        # change within one unit of forward travel in all the cases.
        min_distance = abs(g.v^2 - s.v^2)/(2a)
        min_distance > 0.95 && continue
        tr = solve_totg(s, g, lim; brake=false)
        @test tr.feasible
        @test profile_duration(tr.profile) * speed >= 1 - 1e-9
        peaks = peak_states(tr)
        @test max(abs(peaks.v_min), abs(peaks.v_max)) <= speed*(1 + 1e-8)
        @test max(abs(peaks.a_min), abs(peaks.a_max)) <= a*(1 + 1e-8)
        dp, dv, da = endpoint_error(tr, g)
        @test dp < 1e-7 && dv < 1e-7*speed && da < 1e-7*a
    end
end

@testset "Resample the same plan at independent resolutions" begin
    wp = zeros(2, 5, 2)
    wp[:,1,1] = [1., -0.5]
    wp[:,1,2] = [0., 1.]
    m = ones(2,2)
    args = (zeros(2,3), wp, m, -m, m, -m, m, -m)
    plan, _, original = topico(args...; ts_rollout=0.025)
    @test sample_trajectory(plan; dt=0.025) == original
    coarse = sample_trajectory(plan; dt=0.5)
    @test length(coarse.t) < length(original.t)
    @test coarse.t[end] ≈ sum(s.duration for s in plan)
    @test last.(coarse.P) ≈ wp[:,1,end]
    @test all(>(0), diff(coarse.t))
    @test_throws ArgumentError sample_trajectory(plan; dt=0.025, max_samples=length(original.t)-1)
    @test_throws ArgumentError sample_trajectory(plan; dt=NaN)
    @test_throws ArgumentError sample_trajectory(plan; dt=true)
    @test_throws ArgumentError sample_trajectory(empty(plan))
    @test_throws ArgumentError sample_trajectory([SyncResult(plan[1].trajectories, NaN)])
    @test_throws DimensionMismatch sample_trajectory([plan[1], SyncResult(plan[2].trajectories[1:1], plan[2].duration)])
end

@testset "Small displacements and short delays obey equality constraints" begin
    z = PVA(0., 0., 0.)
    blocked = Limits(0., 0., 1., -1., 1., -1.)
    regular = Limits(1., -1., 1., -1., 1., -1.)
    sr = synchronize_phase([z, z], [PVA(1e-14, 0., 0.), PVA(1., 0., 0.)], [blocked, regular])
    @test isnan(sr.duration) && !sr.trajectories[1].feasible
    moving = PVA(0., 1e12, 0.)
    constant = Limits(1e12, 1e12, 1., -1., 1., -1.)
    @test !solve_totg_timed(moving, moving, constant, 1e-13).feasible
    short = solve_totg_timed(z, z, blocked, 1e-13)
    @test short.feasible && profile_duration(short.profile) == 1e-13
end
