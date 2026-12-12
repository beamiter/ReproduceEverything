@testset "Rest moves with independent acceleration and braking ramps" begin
    start = PVA(0., 0., 0.)
    # With |a|,|j| ≤ 1 the unconstrained peak v satisfies D = v(v+1).
    # The old fixed 10 s acceleration cutoff forced cruise at v = 11.
    lim = Limits(100., -100., 1., -1., 1., -1.)
    tr = solve_totg(start, PVA(1000., 0., 0.), lim)
    @test tr.feasible && within_limits(tr, lim; tol=1e-9)
    @test profile_duration(tr.profile) ≈ 1 + sqrt(4001)
    @test peak_states(tr).v_max ≈ (sqrt(4001) - 1) / 2

    # At peak velocity 2, one ramp lasts 2√2 and the other 3 seconds.
    # Mirroring direction or swapping ramps preserves duration.
    for dir in (-1, 1), (a, b) in ((4., 1.), (1., 4.))
        lim = Limits(2., -2., a, -b, 1., -1.)
        goal = PVA(dir * 10., 0., 0.)
        tr = solve_rest_to_rest_analytic(start, goal, lim)
        @test tr.feasible && within_limits(tr, lim; tol=1e-9)
        @test maximum(endpoint_error(tr, goal)) < 1e-9
        @test profile_duration(tr.profile) ≈ 5 + sqrt(2) + 1.5
    end
    # In the second-order approximation the jerk pulses are tiny, but each
    # changes the acceleration by one unit. Dropping them leaves a stationary axis.
    lim = Limits(2., -2., 1., -1., Inf, -Inf)
    tr = solve_rest_to_rest_analytic(start, PVA(10., 0., 0.), lim)
    @test tr.feasible && within_limits(tr, lim; tol=1e-9)
    @test tr.knots[end].p ≈ 10.
    @test profile_duration(tr.profile) ≈ 7.
end

@testset "Straight-line sync respects the direction of each axis" begin
    start = PVA(0., 0., 0.)
    goals = [PVA(20., 0., 0.), PVA(-10., 0., 0.), start]
    limits = [Limits(5., -0.1, 3., -3., 6., -6.),
              Limits(0., -4., 3., -3., 6., -6.),
              Limits(1., -1., 1., -1., 1., -1.)]
    single = solve_totg(start, goals[1], limits[1])
    @test synchronize_phase([start], goals[1:1], limits[1:1]).duration ≈
          profile_duration(single.profile)
    sr = synchronize_phase(fill(start, 3), goals, limits)
    @test sr.duration ≈ profile_duration(single.profile)
    for (tr, goal, lim) in zip(sr.trajectories, goals, limits)
        @test tr.feasible && within_limits(tr, lim; tol=1e-8)
        @test maximum(endpoint_error(tr, goal)) < 1e-8
    end
    for fraction in (0.1, 0.3, 0.5, 0.8)
        x, y, z = [first(at_time(start, tr.profile, sr.duration*fraction)).p
                   for tr in sr.trajectories]
        @test y ≈ -x/2
        @test iszero(z)
    end
    @test_throws ArgumentError synchronize_phase(PVA[], PVA[], Limits[])
end

@testset "Interception in the waypoint frame" begin
    s0 = PVA(0., 0., 0.)
    lim = Limits(3., -3., 2., -2., 4., -4.)
    # An arrival exists long before the waypoint exceeds v_max. At the old
    # default search seed (50 s) no matching terminal velocity was possible.
    for sign in (1, -1), lower in (0., 4.)
        p, v, a = sign .* (0.5, 0.1, 0.3)
        tr, t = solve_intercept(s0, p, v, a, lim; t_lo=lower)
        @test tr !== nothing
        if tr !== nothing
            @test t ≈ max(lower, 1.7649679) atol=1e-6
            @test tr.feasible && within_limits(tr, lim; tol=1e-6)
            @test profile_duration(tr.profile) ≈ t
            @test tr.knots == integrate_profile(s0, tr.profile)
            @test maximum(endpoint_error(tr, PVA(p+v*t+a*t^2/2, v+a*t, a))) < 1e-6
        end
    end
    tr, t = solve_intercept(s0, 0., 0., 0., lim)
    @test tr !== nothing && iszero(t) && iszero(profile_duration(tr.profile))
    @test solve_intercept(s0, 0.5, 0.1, 0.3, lim; t_lo=10.) == (nothing, Inf)
    @test solve_intercept(s0, 0.5, 3.1, 0., lim) == (nothing, Inf)
    @test_throws ArgumentError solve_intercept(s0, 0., 0., 0., lim; t_lo=-1.)
    @test_throws ArgumentError solve_intercept(s0, 0., 0., 0., lim; t_hi=NaN)
    @test_throws ArgumentError solve_intercept(s0, 0., 0., NaN, lim)
end

@testset "One shared rollout clock across axes and waypoints" begin
    state = zeros(3, 3)
    wp = zeros(3, 5, 2)
    wp[:,1,1] .= (1., 3., 0.)
    wp[:,1,2] .= (2., 3., -1.)
    m = ones(3, 2)
    for sync in (true, false)
        segments, _, s = topico(state, wp, m, -m, m, -m, m, -m; sync, ts_rollout=0.07)
        @test first(s.t) == 0
        @test last(s.t) ≈ sum(seg.duration for seg in segments)
        @test all(0 .< diff(s.t) .<= 0.07 + 1e-12)
        @test all(length(y) == length(s.t) for field in (s.P, s.V, s.A) for y in field)
        cursor = 0.
        for seg in segments
            for (i, tr) in enumerate(seg.trajectories)
                for edge in phase_boundaries(tr.profile)
                    @test any(t -> isapprox(t, cursor+edge; atol=1e-10), s.t)
                end
                aligned = all(eachindex(s.t)) do k
                    t = s.t[k] - cursor
                    0 <= t <= seg.duration || return true
                    k <= length(s.P[i]) || return false
                    expected, _ = at_time(tr.knots[1], tr.profile, t)
                    return maximum(abs.((s.P[i][k] - expected.p, s.V[i][k] - expected.v,
                                         s.A[i][k] - expected.a))) < 1e-8
                end
                @test aligned
            end
            cursor += seg.duration
        end
    end
end

@testset "Uniform validation of typed trajectory data" begin
    for T in (Float32, Float64)
        for ctor in (Limits, Limits{T})
            @test_throws ArgumentError ctor(T.((1, 2, 1, -1, 1, -1))...)
            @test_throws ArgumentError ctor(T.((Inf, -1, 1, -1, 1, -1))...)
            @test_throws ArgumentError ctor(T.((1, -1, 1, -1, NaN, -1))...)
        end
        for ctor in (Profile, Profile{T})
            @test_throws ArgumentError ctor(T[1, 2], T[0])
            @test_throws ArgumentError ctor(T[-1], T[0])
            @test_throws ArgumentError ctor(T[NaN], T[0])
            @test_throws ArgumentError ctor(T[1], T[Inf])
        end
    end
    start = PVA(0., 0., 0.)
    lim = Limits(2., -2., 1., -1., Inf, -Inf)
    for mode in (SyncWait, SyncPhase, SyncLimits), p in (0., 3.)
        tr = solve_totg_timed(start, PVA(p, 0., 0.), lim, 20.; sync_mode=mode)
        @test tr.feasible && within_limits(tr, lim; tol=1e-9)
        @test profile_duration(tr.profile) ≈ 20.
        @test maximum(endpoint_error(tr, PVA(p, 0., 0.))) < 1e-9
    end
end

@testset "A jerk switch need not cross zero acceleration" begin
    # +2, -2, +2 for 0.2, 0.2, 0.5 s stops at 617/3000. Acceleration
    # stays negative until the last knot. The old bridge took 1.837 s.
    lim = Limits(3., -3., 2., -2., 2., -2.)
    for dir in (-1, 1)
        goal = PVA(dir * 617/3000, 0., 0.)
        tr = solve_totg(PVA(0., dir*0.57, -dir), goal, lim)
        @test tr.feasible && within_limits(tr, lim; tol=1e-9)
        @test profile_duration(tr.profile) ≈ 0.9
        @test maximum(endpoint_error(tr, goal)) < 1e-9
        catchup, t = solve_intercept(PVA(0., dir*0.57, 0.), goal.p, 0., dir, lim)
        @test t ≈ 0.9
        @test catchup !== nothing && catchup.feasible && within_limits(catchup, lim; tol=1e-9)
    end
    # Relative-frame cruise can break the world velocity bound. Require
    # the world-frame search to find a valid match even with a small seed.
    lim = Limits(1., -1., 1., -1., 2., -2.)
    tr, t = solve_intercept(PVA(0., 0., 0.), 4., 0., 0.1, lim; t_hi=0.5)
    @test tr !== nothing
    if tr !== nothing
        @test tr.feasible && within_limits(tr, lim; tol=1e-6)
        @test t ≈ 8.099192 atol=1e-5
        @test maximum(endpoint_error(tr, PVA(4+0.05t^2, 0.1t, 0.1))) <= 1e-6
    end
end

@testset "Unequal jerk magnitudes and moving rollouts" begin
    for dir in (-1, 1), d in (0.01, 1., 100.), (jh, jl) in ((0.1, -9.), (4., -0.3))
        lim = Limits(3., -3., 2., -0.4, jh, jl)
        goal = PVA(dir*d, 0., 0.)
        tr = solve_rest_to_rest_analytic(PVA(0., 0., 0.), goal, lim)
        @test tr.feasible && within_limits(tr, lim; tol=1e-8)
        @test maximum(endpoint_error(tr, goal)) < 1e-8
    end
    # After its last knot a short axis continues with zero jerk up to the
    # common horizon, including nonzero terminal velocity and acceleration.
    start = PVA(0., 1., 0.5)
    pr = Profile([1.], [0.])
    tr = TrajectoryResult(pr, integrate_profile(start, pr), 0, 1, true)
    s = sample_trajectory([SyncResult([tr], 3.)]; dt=0.7)
    @test s.P[1] ≈ s.t .+ 0.25 .* s.t.^2
    @test s.V[1] ≈ 1 .+ 0.5 .* s.t
    @test all(==(0.5), s.A[1])
end

@testset "A stationary axis must be allowed to stand still" begin
    start = PVA(0., 0., 0.)
    goal = PVA(2., 0., 0.)
    moving = Limits(2., 1., 1., -1., 2., -2.)
    regular = Limits(2., 0., 1., -1., 2., -2.)
    @test !solve_totg(start, start, moving).feasible
    for target in (start, goal)
        sr = synchronize_phase([start], [target], [moving])
        @test isnan(sr.duration) && !only(sr.trajectories).feasible
    end
    sr = synchronize_phase([start, start], [goal, start], [regular, moving])
    @test isnan(sr.duration) && !sr.trajectories[2].feasible
end

@testset "Moving waypoints return world coordinates" begin
    wp = zeros(1, 5, 2)
    wp[1,:,1] .= (2., 0.25, 0., 0.25, 0.)
    wp[1,:,2] .= (4., 0.1, 0., -0.05, 0.01)
    state = zeros(1, 3)
    m = ones(1, 2)
    segments, times, samples = topico(state, wp, m, -m, m, -m, m, -m)
    @test samples !== nothing
    @test segments[1].trajectories[1].knots[1] == PVA(0., 0., 0.)
    @test segments[2].trajectories[1].knots[1] == segments[1].trajectories[1].knots[end]
    for k in 1:2
        tr = only(segments[k].trajectories)
        p, v, a, vp, ap = wp[1,:,k]
        t = sum(times[1,1:k])
        expected = PVA(p + vp*t + ap*t^2/2, v, a)
        @test maximum(endpoint_error(tr, expected)) < 1e-6
        @test within_limits(tr, Limits(1., -1., 1., -1., 1., -1.); tol=1e-6)
    end
    if samples !== nothing
        @test first(samples.V[1]) == 0.
        @test last(samples.V[1]) ≈ 0.1 atol=1e-6
        @test last(samples.P[1]) ≈ 4. - 0.05sum(times) + 0.005sum(times)^2 atol=1e-6
    end
end

@testset "Two-pulse stop at a Float32 switching boundary" begin
    start = PVA(-0.000155f0, 0.00045000005f0, 0.003f0)
    goal = PVA(0f0, 0f0, 0f0)
    lim = Limits(1f0, -1f0, 1f0, -1f0, 0.01f0, -0.03f0)
    tr = solve_totg(start, goal, lim; brake=false)
    @test tr.feasible && within_limits(tr, lim)
    @test maximum(endpoint_error(tr, goal)) < 1f-8
    @test profile_duration(tr.profile) ≈ 0.5f0 atol=1f-6
end

@testset "Mixed-precision synchronization" begin
    z = PVA(0., 0., 0.)
    z32 = PVA(0f0, 0f0, 0f0)
    lim = Limits(3., -3., 2., -2., 2., -2.)
    lim32 = Limits(3f0, -3f0, 2f0, -2f0, 2f0, -2f0)
    for solve in (synchronize_axes, synchronize_phase)
        sr = solve([z32, z], [PVA(1f0, 0f0, 0f0), z], [lim32, lim])
        @test sr.duration isa Float64
        @test all(tr -> tr.feasible && profile_duration(tr.profile) ≈ sr.duration, sr.trajectories)
        @test sr.trajectories[1].knots[end].p ≈ 1.
    end
end

@testset "A receding waypoint can be unreachable at every horizon" begin
    m = ones(1, 2)
    wp = zeros(1, 5, 2)
    wp[1, 1, 1] = wp[1, 5, 1] = 1.  # 1 + t²/2 > t, but speed is bounded by 1
    segments, times, samples = topico(zeros(1, 3), wp, m, -m, m, -m, m, -m)
    @test all(sr -> isnan(sr.duration), segments)
    @test all(isnan, times)
    @test samples === nothing
end

@testset "Unsynchronized continuation must obey speed limits" begin
    wp = zeros(2, 5, 1)
    wp[1,1:3,1] .= (0.5, 0.5, 0.5)
    wp[2,1,1] = 6.
    m = ones(2, 1)
    # First axis finishes at 1.884 s. Extending at a=0.5 to 8 s used to
    # publish a terminal speed of 3.558 under a speed cap of 1.
    for dt in (0., 0.1)
        segments, times, samples = topico(zeros(2, 3), wp, m, -m, m, -m, m, -m;
                                         sync=false, ts_rollout=dt)
        @test isnan(only(segments).duration)
        @test !only(segments).trajectories[1].feasible
        @test all(isnan, times)
        @test samples === nothing
    end
end
