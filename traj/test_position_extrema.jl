using Test
using .JuliaFunTraj

function extrema_fixture(start, times, jerks)
    pr = Profile(times, jerks)
    return TrajectoryResult(pr, integrate_profile(start, pr), 0, 1, true)
end

@testset "Continuous position extrema" begin
    # Velocity (t-0.2)(t-0.8). Both extrema are strictly inside one pulse.
    for scale in (1., 1e-200, 1e200)
        tr = extrema_fixture(PVA(0., 0.16scale, -scale), [1.], [2scale])
        ex = position_extrema(tr)
        @test ex.t_max ≈ 0.2 atol=1e-14
        @test ex.t_min ≈ 0.8 atol=1e-14
        @test ex.p_max / scale ≈ 11/750 atol=1e-14
        @test ex.p_min / scale ≈ -8/375 atol=1e-14
        @test ex.segment_min == ex.segment_max == 1
    end
    # A naive quadratic formula rounds the first root to zero.
    near = position_extrema(extrema_fixture(PVA(0., 1e-18, -1.), [1.], [1.]))
    @test near.t_max ≈ 1e-18
    @test near.p_max ≈ 5e-37
    # A repeated velocity root is not an extremum and a zero-width phase
    # with an unrelated jerk never creates one.
    tangent = extrema_fixture(PVA(2., 0.25, -1.), [0., 1., 0.], [1e9, 2., -1e9])
    @test position_extrema(tangent).t_max == 1
    @test position_extrema(tangent).t_min == 0
    fixed = extrema_fixture(PVA(2f0, 0f0, 0f0), Float32[], Float32[])
    @test position_extrema(fixed) ==
        (p_min=2., p_max=2., t_min=0., t_max=0., segment_min=1, segment_max=1)
    @test position_extrema(SyncResult([fixed], 1f0), [0]).t_max == 0

    # Eight commands share the same rounded absolute time after a long
    # coast. The pulse train reaches 2 before returning to its start.
    h = 1e-17
    times = vcat(1., fill(h, 8))
    jerks = vcat(0., [1., -1., -1., 1., -1., 1., 1., -1.] / h^3)
    pulse = extrema_fixture(PVA(0.,0.,0.), times, jerks)
    @test profile_duration(pulse.profile) == 1.
    @test position_extrema(pulse).p_max ≈ 2.
    @test position_extrema(pulse).p_min ≈ 0. atol=1e-14
    hold = extrema_fixture(PVA(1.,0.,0.), [1.], [0.])
    @test position_extrema(SyncResult([pulse,hold], 1.), [1.,-1.]).p_max ≈ 1.
end

@testset "Projected positions across axes, phases and waypoints" begin
    # Each position is increasing. Their difference has two reversals,
    # neither at a knot of either profile.
    x = extrema_fixture(PVA(0., 4., 0.), [0.11, 0.89], [0., 0.])
    y = extrema_fixture(PVA(0., 3.84, 1.), [0.6, 0., 0.4], [-2., 999., -2.])
    sr = SyncResult([x,y], 1.)
    @test position_extrema(x).t_max == position_extrema(y).t_max == 1.
    ex = position_extrema(sr, [1,-1])
    @test ex.t_max ≈ 0.2 atol=1e-13
    @test ex.t_min ≈ 0.8 atol=1e-13
    @test ex.p_max ≈ 11/750 atol=1e-13
    @test ex.p_min ≈ -8/375 atol=1e-13
    @test position_extrema(sr, [-1,1]).p_max ≈ -ex.p_min

    # A shorter axis continues at its final acceleration until the shared
    # horizon. Its turning point occurs well after its last jerk command.
    short = extrema_fixture(PVA(0., 2., -1.), [0.25], [0.])
    full = SyncResult([short], 5.)
    ex = position_extrema(full, [1.])
    @test ex.p_max == 2. && ex.t_max == 2.
    @test ex.p_min == -2.5 && ex.t_min == 5.
    # Segment 1 covers t ∈ [-0.2,0] for the very same parabola.
    prev = extrema_fixture(PVA(-0.42, 2.2, -1.), [0.2], [0.])
    plan = [SyncResult([prev], 0.2), full]
    ex = position_extrema(plan, [1.])
    @test ex.t_max ≈ 2.2
    @test ex.t_min ≈ 5.2
    @test ex.segment_max == ex.segment_min == 2
    @test position_extrema([first(plan),SyncResult([short],1.)], [1.]).segment_min == 1
    @test position_extrema(sr, [big"1.0",big"-1.0"]).p_max isa BigFloat

    @test_throws DimensionMismatch position_extrema(sr, [1.])
    @test_throws DimensionMismatch position_extrema([sr, full], [1., 1.])
    @test_throws ArgumentError position_extrema(empty(plan), [1.])
    @test_throws ArgumentError position_extrema(sr, [NaN, 0.])
    @test_throws ArgumentError position_extrema(sr, [true, false])
    @test_throws ArgumentError position_extrema(SyncResult([x], Inf), [1.])
    @test_throws ArgumentError position_extrema(TrajectoryResult(x.profile,x.knots,0,1,false))
    @test_throws ArgumentError position_extrema(TrajectoryResult(x.profile,x.knots[1:1],0,1,true))
    @test_throws ArgumentError position_extrema(sr, [floatmax(Float64),0.])
end
