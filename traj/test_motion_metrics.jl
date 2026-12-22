using Test, Random
using .JuliaFunTraj

function metrics_fixture(v, a, times, jerks)
    profile = Profile(times, jerks)
    knots = integrate_profile(PVA(zero(v), v, a), profile)
    return TrajectoryResult(profile, knots, 0, 1, true)
end

@testset "Analytic motion integrals and clipping" begin
    # v = t², a = 2t. The intervening zero-width command has no cost.
    tr = metrics_fixture(0., 0., [.25, 0., .75], [2., 1e200, 2.])
    full = motion_metrics(tr)
    @test full.duration == 1
    @test full.integral_v2 == 1/5
    @test full.integral_a2 == 4/3
    @test full.integral_j2 == 4
    @test full.rms_velocity ≈ sqrt(1/5)
    @test full.rms_acceleration ≈ sqrt(4/3)
    @test full.rms_jerk == 2
    @test full == motion_metrics(tr; t_start=-3, t_stop=5)
    clipped = motion_metrics(tr; t_start=1//8, t_stop=.5)
    @test clipped.duration == 3/8
    @test clipped.integral_v2 ≈ (.5^5 - .125^5)/5
    @test clipped.integral_a2 ≈ 4*(.5^3 - .125^3)/3
    @test clipped.integral_j2 == 1.5
    for (a,b) in ((-5,-1), (.5,.5), (1,3))
        m = motion_metrics(tr; t_start=a, t_stop=b)
        @test iszero(m.duration)
        @test all(iszero, only(m.per_axis))
        @test iszero(m.rms_velocity) && iszero(m.rms_acceleration) && iszero(m.rms_jerk)
    end

    # After t=1 the short axis continues at acceleration 2. The long
    # axis is cut before its last command. The next segment starts afresh.
    y = metrics_fixture(3., 0., [2.,1.], [0.,100.])
    seg = SyncResult([tr,y], 2.)
    @test motion_metrics(seg).integral_v2 ≈ 1/5 + 13/3 + 18
    x2 = metrics_fixture(-4., 0., Float64[], Float64[])
    y2 = metrics_fixture(0., 0., [1.], [0.])
    @test motion_metrics(x2).duration == 0
    plan = [seg, SyncResult([x2,y2], 1.)]
    m = motion_metrics(plan; t_start=1., t_stop=2.25)
    @test m.duration == 1.25
    @test m.per_axis[1].integral_v2 ≈ 13/3 + 4
    @test m.per_axis[2].integral_v2 == 9
    @test m.integral_v2 ≈ 13/3 + 13
    @test m.rms_velocity ≈ sqrt(m.integral_v2 / 1.25)
    @test m.integral_a2 == 4 && m.rms_acceleration ≈ sqrt(4/1.25)
    @test m.integral_j2 == m.rms_jerk == 0
end

# Independent 3-point Gauss-Legendre quadrature. On each knot interval
# all squared signals are polynomials of degree at most four. Use the
# stored knots for evaluation, including a possible zero-jerk tail.
function quadrature_metrics(tr, limit, lo, hi)
    edges = vcat(phase_boundaries(tr.profile), limit)
    energy = zeros(3)
    for (i,s) in enumerate(tr.knots)
        left, right = max(lo,edges[i]), min(hi,limit,edges[i+1])
        left < right || continue
        j = i < length(tr.knots) ? tr.profile.jerks[i] : 0.
        for (node, weight) in ((-sqrt(.6),5/9), (0.,8/9), (sqrt(.6),5/9))
            t = (left+right)/2 + (right-left)*node/2 - edges[i]
            v = s.v + s.a*t + j*t^2/2
            a = s.a + j*t
            energy .+= (right-left)*weight/2 .* (v^2,a^2,j^2)
        end
    end
    return energy
end

@testset "Asynchronous windows against polynomial quadrature" begin
    rng = MersenneTwister(1027)
    for _ in 1:100
        # Dyadic commands give exact stored velocity and acceleration knots.
        trajectories = map(1:3) do _
            n = rand(rng,0:8)
            metrics_fixture(rand(rng,-8:8)/4, rand(rng,-8:8)/4,
                            rand(rng,0:8,n) ./ 8, rand(rng,-8:8,n) ./ 4)
        end
        seg = SyncResult(trajectories, rand(rng,1:24)/8)
        lo, hi = minmax(rand(rng)*seg.duration, rand(rng)*seg.duration)
        m = motion_metrics(seg; t_start=lo, t_stop=hi)
        @test motion_metrics(MotionMetricIndex(seg); t_start=lo, t_stop=hi) == m
        ref = zeros(3)
        for (tr,axis) in zip(trajectories,m.per_axis)
            values = quadrature_metrics(tr, seg.duration, lo, hi)
            @test [axis.integral_v2,axis.integral_a2,axis.integral_j2] ≈ values atol=1e-13 rtol=1e-12
            ref .+= values
        end
        @test [m.integral_v2,m.integral_a2,m.integral_j2] ≈ ref atol=1e-13 rtol=1e-12
        @test [m.rms_velocity,m.rms_acceleration,m.rms_jerk] ≈ sqrt.(ref ./ (hi-lo)) atol=1e-12 rtol=1e-12
    end

    # Changing free coordinates increases mean squared jerk by their
    # squared norm, including on a non-uniform phase grid.
    basis = JerkBasis([.125, .25, 1., .375, .25])
    start = [PVA(0.,0.,0.), PVA(1.,1.,1.)]
    goals = reverse(start)
    coords = [2. -1.; .25 .75]
    minimum = motion_metrics(jerk_plan(basis,start,goals))
    changed = motion_metrics(jerk_plan(basis,start,goals,coords))
    @test changed.rms_jerk^2 - minimum.rms_jerk^2 ≈ sum(abs2,coords)
end

@testset "Motion metric scales and input validation" begin
    # A short pulse survives despite its rounded absolute endpoint.
    h = 2.0^(-60)
    pulse = metrics_fixture(0.,0.,[1.,h],[0.,1/h])
    @test profile_duration(pulse.profile) == 1
    @test motion_metrics(pulse).integral_j2 == 1/h
    tail = motion_metrics(pulse; t_start=1)
    @test tail.duration == h && tail.rms_jerk == 1/h
    @test motion_metrics(pulse; t_stop=1).integral_j2 == 0

    for scale in (1e200, 1e-200, floatmin(Float64), nextfloat(0.))
        m = motion_metrics(metrics_fixture(scale,0.,[1.],[0.]))
        @test m.rms_velocity == scale
    end
    @test motion_metrics(metrics_fixture(1f0,0f0,[1f0],[0f0])).integral_v2 === 1.
    wide = metrics_fixture(big"1.0",big"0.0",[big"1.0"],[big"0.0"])
    @test motion_metrics(wide).integral_v2 isa BigFloat

    tr = metrics_fixture(1.,0.,[1.],[0.])
    seg = SyncResult([tr],1.)
    for invalid in (NaN, Inf, -Inf, true)
        @test_throws ArgumentError motion_metrics(tr; t_start=invalid)
        @test_throws ArgumentError motion_metrics(tr; t_stop=invalid)
    end
    @test_throws ArgumentError motion_metrics(tr; t_start=1, t_stop=.5)
    @test_throws ArgumentError motion_metrics(empty([seg]))
    @test_throws ArgumentError motion_metrics(SyncResult([tr], Inf))
    @test_throws ArgumentError motion_metrics(TrajectoryResult(tr.profile,tr.knots,0,1,false))
    @test_throws DimensionMismatch motion_metrics([seg,SyncResult([tr,tr],1.)])
    tr.knots[end] = PVA(2.,1.,0.)
    @test_throws ArgumentError motion_metrics([seg]; t_stop=0)
end

@testset "Indexed windows, segment resets and snapshot isolation" begin
    x = metrics_fixture(2., 1., [0., .25, .125], [1e9, 2., -3.])
    y = metrics_fixture(-1., 0., [.5, 1.], [1., -2.])
    blank = metrics_fixture(0., 0., Float64[], Float64[])
    first = SyncResult([x,y], 1.)
    second = SyncResult([blank,x], .75)
    plan = [first, SyncResult([x,y], 0.), second]
    index = MotionMetricIndex(plan)
    @test index.duration == 7//4
    @test motion_metrics(index) == motion_metrics(plan)
    @test motion_metrics(MotionMetricIndex(blank)) == motion_metrics(blank)
    for left in (-1, 0., 1//7, .25, .375, .5, .999, 1, 1.2, 1.25, 1.75, 2),
        right in (0., 1//7, .25, .375, .5, 1, 1.25, 1.75, 2, nothing)
        !isnothing(right) && left > right && continue
        @test motion_metrics(index; t_start=left, t_stop=right) ==
              motion_metrics(plan; t_start=left, t_stop=right)
    end
    for invalid in (NaN, Inf, -Inf, true)
        @test_throws ArgumentError motion_metrics(index; t_start=invalid)
        @test_throws ArgumentError motion_metrics(index; t_stop=invalid)
    end
    @test_throws ArgumentError motion_metrics(index; t_start=1, t_stop=.5)
    @test_throws ArgumentError MotionMetricIndex(empty(plan))
    @test_throws DimensionMismatch MotionMetricIndex([first, SyncResult([x], 1.)])

    expected = motion_metrics(plan; t_start=.17, t_stop=1.5)
    x.profile.jerks[2] = 20.
    @test_throws ArgumentError MotionMetricIndex(plan)
    empty!(plan)
    empty!(x.knots)
    @test motion_metrics(index; t_start=.17, t_stop=1.5) == expected
end

@testset "Exact prefixes preserve very small differences" begin
    h = 2.0^(-60)
    pulse = metrics_fixture(0., 0., [1.,h,h], [0.,1/h,-2/h])
    index = MotionMetricIndex(pulse)
    @test index.duration == 1 + 2*Rational{BigInt}(h)
    @test motion_metrics(index) == motion_metrics(pulse)
    @test motion_metrics(index; t_start=1).duration == 2h
    @test motion_metrics(index; t_stop=1).integral_j2 == 0
    t = 1 + Rational{BigInt}(h)
    @test motion_metrics(index; t_start=t).rms_jerk == 2/h
    @test motion_metrics(index; t_start=t, t_stop=t+Rational{BigInt}(h)/2) ==
          motion_metrics(pulse; t_start=t, t_stop=t+Rational{BigInt}(h)/2)

    # A saturated first integral must leave an ordinary second one intact.
    huge = metrics_fixture(1e200, 0., [1.], [0.])
    small = metrics_fixture(1., 0., [1.], [0.])
    index = MotionMetricIndex([SyncResult([huge],1.), SyncResult([small],1.)])
    @test isinf(motion_metrics(index).integral_v2)
    @test motion_metrics(index; t_start=1) == motion_metrics(small)

    for T in (Float32, BigFloat)
        tr = metrics_fixture(T(1), T(2), T[.1,.2,.3], T[3.,4.,-1.])
        @test motion_metrics(MotionMetricIndex(tr); t_start=1//3) ==
              motion_metrics(tr; t_start=1//3)
    end
end

@testset "Exact clipping and zero-jerk continuation at waypoints" begin
    # 0.1 + rounded(1 - 0.1) exceeds one by 2^-55 in exact arithmetic.
    short = metrics_fixture(2., 0., [.1], [0.])
    coast = SyncResult([short], 1.)
    rest = metrics_fixture(0., 0., Float64[], Float64[])
    plan = [coast, SyncResult([rest], 1.)]
    @test MotionMetricIndex(coast).duration == 1
    @test MotionMetricIndex(plan).duration == 2
    for source in (coast, MotionMetricIndex(coast))
        @test motion_metrics(source; t_start=1).duration == 0
        @test motion_metrics(source).integral_v2 == 4
    end
    for source in (plan, MotionMetricIndex(plan))
        m = motion_metrics(source; t_start=1, t_stop=nextfloat(1.))
        @test m.duration == eps(1.)
        @test m.rms_velocity == 0
    end

    # A real 0.9 s phase, unlike a synthetic pad, must survive intact.
    genuine = metrics_fixture(2., 0., [.1,.9], [0.,0.])
    @test motion_metrics(MotionMetricIndex(genuine); t_start=1).duration == 2.0^(-55)

    # Rounding the trimmed phase to 0.7 would erase the final jerk here.
    long = metrics_fixture(0., 0., [.3,2.,1.], [0.,2.,999.])
    clipped = SyncResult([long], 1.)
    tick = 1 // (big(1) << 56)
    for source in (clipped, MotionMetricIndex(clipped))
        m = motion_metrics(source; t_start=1-tick, t_stop=1)
        @test m.duration == tick
        @test m.integral_j2 == 4tick
        @test m.rms_jerk == 2
    end

    # Another axis extends the common exact horizon. No clipped command
    # may leak into the continuation, even for an empty or truncated row.
    mixed = SyncResult([long, rest, genuine], 1.)
    for source in (mixed, MotionMetricIndex(mixed))
        m = motion_metrics(source; t_start=1)
        @test m.duration == 2tick
        @test m.rms_jerk == 0 && m.rms_velocity > 0
        @test m.per_axis[1].rms_acceleration ≈ 1.4
        @test all(iszero, m.per_axis[2])
    end
end

@testset "Adjacent reporting windows" begin
    tr = metrics_fixture(0., 0., [.25, 0., .75], [2., 1e200, 2.])
    index = MotionMetricIndex(tr)
    edges = [-1//1, 0//1, 1//8, 1//8, 1//2, 1//1, 2//1]
    batch = motion_metrics(index, edges)
    @test length(batch) == length(edges)-1
    @test batch == [motion_metrics(index; t_start=a, t_stop=b) for (a,b) in zip(edges, edges[2:end])]
    @test sum(r.integral_j2 for r in batch) == motion_metrics(index).integral_j2
    @test sum(r.integral_a2 for r in batch) ≈ motion_metrics(index).integral_a2
    @test sum(r.integral_v2 for r in batch) ≈ motion_metrics(index).integral_v2
    @test isempty(motion_metrics(index, Float64[]))
    @test isempty(motion_metrics(index, [1//3]))
    for bad in ([0, NaN], [Inf], [false], [1, 0], [3, 2], [0, "1"])
        @test_throws ArgumentError motion_metrics(index, bad)
    end
    rng = MersenneTwister(521)
    for _ in 1:10
        edges = sort!(rand(rng, 20) .* 2 .- .5)
        @test motion_metrics(index, edges) == [motion_metrics(tr; t_start=a, t_stop=b) for (a,b) in zip(edges, edges[2:end])]
    end
end

@testset "Adjacent synchronized and exact-boundary windows" begin
    tick = 1 // (big(1) << 56)
    long = metrics_fixture(0., 0., [1.], [2.])
    short = metrics_fixture(1., 0., [.5], [0.])
    plan = [SyncResult([long, short], 1.), SyncResult([short, long], 1.)]
    index = MotionMetricIndex(plan)
    edges = [0//1, 1//2, 1-tick, 1//1, 1+tick, 3//2, 2//1]
    batch = motion_metrics(index, edges)
    @test batch == [motion_metrics(plan; t_start=a, t_stop=b) for (a,b) in zip(edges, edges[2:end])]
    @test batch[3].duration == tick
    @test batch[3].integral_j2 == 4tick
    @test length(batch[3].per_axis) == 2
    @test sum(r.integral_j2 for r in batch) == motion_metrics(index).integral_j2
    @test motion_metrics(index, @view(edges[2:5])) == batch[2:4]
end
