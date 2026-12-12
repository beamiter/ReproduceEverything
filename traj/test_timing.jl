@testset "Known feasible fixed-time moves" begin
    # Reproduce a known four-pulse motion without passing its phases to the solver.
    # The old shortest candidate took 1.97 s for the first 1.16 s witness.
    for dir in (-1, 1), (v, a, jh, jl, times, jerks) in (
            (-0.414, 0.484, 3.345, -1.495, [0.402, 0.265, 0.181, 0.309], [-0.084, 0.312, -0.105, 0.507]),
            (-0.426, -0.257, 3.177, -3.019, [0.103, 0.400, 0.125, 0.104], [0.501, -0.665, 0.400, 0.375]))
        lim = Limits(3., -3., 2., -2., dir > 0 ? jh : -jl, dir > 0 ? jl : -jh)
        s = PVA(0., dir*v, dir*a)
        witness = Profile(times, dir .* jerks)
        goal = last(integrate_profile(s, witness))
        base = solve_totg(s, goal, lim)
        @test base.feasible && within_limits(base, lim; tol=1e-8)
        @test maximum(endpoint_error(base, goal)) < 1e-8
        @test profile_duration(base.profile) <= sum(times) + 1e-8
        tr = solve_totg_timed(s, goal, lim, sum(times); base, sync_v=false, sync_a=false)
        @test tr.feasible && within_limits(tr, lim; tol=1e-8)
        @test profile_duration(tr.profile) ≈ sum(times) atol=1e-9
        @test maximum(endpoint_error(tr, goal)) < 1e-8
    end
end

@testset "Directional jerk caps and degenerate durations" begin
    z = PVA(0., 0., 0.)
    for lim in (Limits(2., -2., 1., -1., Inf, -1.), Limits(2., -2., 1., -1., 1., -Inf))
        for p in (5., -5.), solve in (solve_totg, solve_second_order)
            goal = PVA(p, 0., 0.)
            tr = solve(z, goal, lim)
            @test tr.feasible && within_limits(tr, lim; tol=1e-8)
            @test maximum(endpoint_error(tr, goal)) < 1e-8
        end
    end
    lim = Limits(3., -3., 2., -2., 2., -1.)
    for start in (PVA(0., 1., 0.), PVA(3., -0.4, 0.2))
        tr = solve_totg(start, start, lim)
        @test tr.feasible && iszero(profile_duration(tr.profile))
        @test last(tr.knots) == start
        @test !solve_totg_timed(start, start, lim, 1.; sync_mode=SyncWait).feasible
        for j in (lim.j_max, lim.j_min)
            goal = PVA(step_pva(start.p, start.v, start.a, j, 0.5)...)
            tr = solve_totg(start, goal, lim)
            @test tr.feasible && within_limits(tr, lim; tol=1e-8)
            @test maximum(endpoint_error(tr, goal)) < 1e-8
            @test profile_duration(tr.profile) ≈ 0.5 atol=1e-7
        end
    end
end

@testset "Duration snapping is upward and idempotent" begin
    for step in (0.01, 1e-8, 0.01f0)
        for n in (1, 57, 1000)
            t = n*step
            @test duration_discretize(t, step) == t
            @test duration_discretize(prevfloat(t), step) == t
            @test duration_discretize(nextfloat(t), step) == (n+1)*step
        end
        @test duration_discretize(eps(step)/10, step) == step
    end
    for x in (Inf, NaN, -Inf)
        @test_throws ArgumentError duration_discretize(x, 0.1)
        @test_throws ArgumentError duration_discretize(1., x)
    end
end

@testset "A narrow pulse survives the moving-boundary solve" begin
    # All three cases have a legal saturated profile. Solving in total
    # duration lost the first pulse width, returning an 88.84 s trajectory
    # for a move that needs at most 0.878 s.
    for (start, durations, jerk) in (
        (PVA(0., 0.18373154433898065, -0.29841384540078875),
         [0.5022017226636424, 2.5623401284047476e-8, 0.3751121033379947],
         [0.015489295960070244, -0.012364409970824683, 0.015489295960070244]),
        (PVA(0., 5206.974256822433, -31.857082927912938),
         [3.1180065653825087e-6, 52.021765681836065, 17.975616127413765],
         [0.03181519291742089, -6.9285720750058655, 0.03181519291742089]),
        (PVA(0., -120900.73783119919, -266.7235130941354),
         [437.1449275069384, 347.64860843143475, 279.75758592217966],
         [-87.7877316793716, 4.454198833927039, -87.7877316793716]))
        lim = Limits(1e8, -1e8, 1e5, -1e5, maximum(jerk), minimum(jerk))
        goal = last(integrate_profile(start, Profile(durations, jerk)))
        tr = solve_totg(start, goal, lim; brake=false)
        @test tr.feasible && within_limits(tr, lim)
        @test profile_duration(tr.profile) <= sum(durations) + 1e-6
        @test maximum(endpoint_error(tr, goal)) <= 1e-6
    end
end

@testset "Rest bridge with different stopping positions" begin
    # Both ends may need to move away from the target before reaching rest.
    # A single guessed rest position used to fail on these asymmetric boxes.
    for (bounds, initial, target) in (
        ((3.707, -1.531, 1.120, -1.503, 4.947, -10.283),
         (-0.295, -0.779, -0.379), (-0.084, -0.026, -0.205)),
        ((3.919, -4.365, 2.055, -1.211, 10.128, -1.374),
         (-0.364, 0.761, 0.149), (-1.293, 0.140, 0.107)),
        ((4.920, -1.437, 1.042, -1.015, 1.822, -9.379),
         (0.007, -0.488, -0.473), (-0.120, 0.667, 0.470)))
        s, g, lim = PVA(initial...), PVA(target...), Limits(bounds...)
        tr = solve_totg(s, g, lim; brake=false)
        @test tr.feasible && within_limits(tr, lim; tol=1e-6)
        @test maximum(endpoint_error(tr, g)) <= 1e-6
        @test tr.knots == integrate_profile(s, tr.profile)
    end
end

@testset "Moving phase stretch is invariant to world origin" begin
    lim = Limits(3., -3., 2., -2., 2., -2.)
    for origin in (0., 1e9, -1e9)
        s = PVA(origin, 1., 0.)
        coast = Profile([1.], [0.])
        base = TrajectoryResult(coast, integrate_profile(s, coast), 8, 1, true)
        shifted = solve_totg_timed(s, last(base.knots), lim, 2.; base, sync_mode=SyncPhase)
        @test !shifted.feasible
    end
end
