using Test
using .JuliaFunTraj
_evaluation_attempt(f) = try f() catch error; error end

@testset "Multi-axis evaluation precision and pulse boundaries" begin
    @test_throws ArgumentError evaluate_segments(zeros(2,1), zeros(2,1),
        zeros(2), zeros(3), zeros(2))
    @test_throws ArgumentError cut_segments_to_time([[1.]], [[1.,2.]], [1.])
    result = _evaluation_attempt(() -> evaluate_segments(ones(Int,1,1), ones(Int,1,1), [0],[0],[0]))
    @test result == (fill(1/6,1,1), fill(.5,1,1), fill(1.,1,1))
    @test _evaluation_attempt(() -> evaluate_at_time([0],[0],[0], [[1]], [[1]], [.5])) ==
        ([1/48], [.125], [.5], [1.])
    @test _evaluation_attempt(() -> evolve_waypoints([0 0 0 0 1], [.5])) ==
        [.125 0. 0. .5 1.]
    p,v,a,j = evaluate_at_time([0.],[0.],[0.], [[1e-13]], [[1e13]], [0.])
    @test (p,v,a) == ([0.],[0.],[0.])
    _,_,a,_ = evaluate_at_time([0.],[0.],[0.], [[1e-13]], [[1e13]], [5e-14])
    @test a ≈ [.5]
    times,_ = cut_segments_to_time([[1e-13]], [[1e13]], [1.5e-13])
    @test sum(times[1]) == 1.5e-13
end

@testset "Public evaluation shapes, types and exact switches" begin
    for (p,v,a) in ((zeros(2),zeros(1),zeros(2)), (zeros(2),zeros(2),zeros(1)),
                    (zeros(2),zeros(3),zeros(2)))
        @test_throws ArgumentError evaluate_segments(zeros(2,1), zeros(2,1),p,v,a)
    end
    @test_throws ArgumentError evaluate_segments(zeros(1,1),zeros(1,2),[0.],[0.],[0.])
    @test_throws ArgumentError evaluate_at_time([0.],[0.,0.],[0.],[[1.]],[[0.]],[1.])
    for (times,jerks) in (([[1.,1.]],[[1.]]), ([[1.]],[[1.,2.]]))
        @test_throws ArgumentError cut_segments_to_time(times,jerks,[1.])
        @test_throws ArgumentError evaluate_at_time([0.],[0.],[0.],times,jerks,[1.])
    end
    for invalid in (NaN,Inf,-1.)
        @test_throws ArgumentError evaluate_segments(fill(invalid,1,1),zeros(1,1),[0.],[0.],[0.])
        @test_throws ArgumentError cut_segments_to_time([[invalid]],[[0.]],[1.])
        @test_throws ArgumentError cut_segments_to_time([[1.]],[[0.]],[invalid])
    end
    @test_throws ArgumentError evaluate_segments(ones(1,1),fill(NaN,1,1),[0.],[0.],[0.])
    @test_throws ArgumentError cut_segments_to_time([[1.]],[[Inf]],[1.])

    # Common promotion happens before allocation, retaining a Float64 increment
    # that a Float32 output slot would round away.
    p,v,a = evaluate_segments(ones(1,1),zeros(1,1),Float32[1e8],Float32[.5],Float32[0])
    @test p[1] == 1e8 + .5
    @test eltype(p) == Float64
    p,v,a,j = evaluate_at_time(Float32[1e8],Float32[.5],Float32[0],[[1.]],[[0.]],[1.])
    @test p == [1e8+.5]
    @test eltype(p) == eltype(v) == eltype(a) == eltype(j) == Float64
    p,v,a = evaluate_segments(ones(Float32,1,1),zeros(Float32,1,1),
        Float32[0],Float32[.5],Float32[0])
    @test eltype(p) == eltype(v) == eltype(a) == Float32

    # Tiny nonzero pulses are preserved before, at, and after their endpoint.
    for t in (0.,5e-14,1e-13,1.5e-13)
        p,v,a,j = evaluate_at_time([0.],[0.],[0.],[[1e-13]],[[1e13]],[t])
        pulse = min(t,1e-13)
        coast = max(0., t-1e-13)
        expected_a = 1e13*pulse
        expected_v = 1e13*pulse^2/2 + expected_a*coast
        expected_p = 1e13*pulse^3/6 + (1e13*pulse^2/2)*coast + expected_a*coast^2/2
        @test p[1] ≈ expected_p atol=1e-40
        @test v[1] ≈ expected_v atol=1e-28
        @test a[1] ≈ expected_a atol=1e-15
        @test j == [t <= 1e-13 ? 1e13 : 0.]
        cut,_ = cut_segments_to_time([[1e-13]],[[1e13]],[t])
        @test sum(cut[1]) == t
    end
    near = 1. + 5e-14
    _,_,a,_ = evaluate_at_time([0.],[0.],[0.],[[1.,1e-13]],[[0.,1e13]],[near])
    @test a[1] == (near-1.)*1e13
    _,_,a,j = evaluate_at_time([0.],[0.],[0.],[[1.,0.,1.]],[[2.,99.,-2.]],[1.])
    @test a == [2.]
    @test j == [-2.]
    p,v,a,j = evaluate_at_time([2],[3],[4],[Float64[]],[Float64[]],[.5])
    @test (p,v,a,j) == ([4.],[5.],[4.],[0.])
    p,v,a = evaluate_segments(zeros(2,0),zeros(2,0),[0,0],[0,0],[0,0])
    @test size(p) == size(v) == size(a) == (2,0)
    times,jerks = [[1.,2.]], [[3.,4.]]
    cut,jcut = cut_segments_to_time(times,jerks,[.5])
    cut[1][1],jcut[1][1] = 99.,99.
    @test times == [[1.,2.]] && jerks == [[3.,4.]]
    original_times = [[.13,.37,.21,.17]]
    original_jerks = [[2.,-3.,1.,0.]]
    cut,jcut = cut_segments_to_time(original_times,original_jerks,[sum(original_times[1])])
    @test cut == original_times && jcut == original_jerks
    float_times = [Float32[.13,.37,.21,.17]]
    cut,jcut = cut_segments_to_time(float_times,original_jerks,[Float64(sum(float_times[1]))])
    @test cut == [Float64.(float_times[1])] && jcut == original_jerks
    # A tiny but dynamically meaningful terminal pulse remains present at the
    # profile's own rounded end time, even after a much longer prefix.
    pulse_times = [[1.,1e-17]]
    cut,jcut = cut_segments_to_time(pulse_times,[[0.,1e17]],[sum(pulse_times[1])])
    @test cut == pulse_times && jcut == [[0.,1e17]]

    # Evolving waypoints keeps free endpoint V/A columns and uses the same
    # stable integration path for large time values with zero acceleration.
    w = [0. NaN NaN 1. 0.]
    moved = evolve_waypoints(w,[2.])
    @test moved[1,1] == 2. && moved[1,4] == 1.
    @test isnan(moved[1,2]) && isnan(moved[1,3])
    @test w[1,1] == 0.
    @test evolve_waypoints([1. 0 0 0 0],[1e200])[1,1] == 1.
    @test evolve_waypoints([0 0 0 1 0],[-.5])[1,1] == -.5
    @test evolve_waypoints(Float32[1e8 0 0 .5 0],[1.])[1,1] == 1e8+.5
    @test_throws ArgumentError evolve_waypoints(w,[Inf])
    @test_throws ArgumentError evolve_waypoints(w,[1.,2.])
    state,amax,amin = compensate_global([0 0 0],[.5],ones(Int,1,1),-ones(Int,1,1))
    @test state == [0. 0. .5]
    @test amax == fill(1.5,1,1) && amin == fill(-.5,1,1)
end

@testset "Absolute query times preserve short pulses at phase boundaries" begin
    start = PVA(0., 0., 0.)
    pr = Profile([0.1, 0.2, 1e-13, 1.0], [0., 0., 1e13, 0.])
    knots = integrate_profile(start, pr)
    edges = phase_boundaries(pr)
    for i in (3, 4)
        state, left_jerk = at_time(start, pr, edges[i])
        @test state == knots[i]
        @test left_jerk == pr.jerks[i-1]
        p, v, a, j = evaluate_at_time([0.], [0.], [0.], [pr.times], [pr.jerks], [edges[i]])
        @test PVA(p[1], v[1], a[1]) == knots[i]
        @test j[1] == pr.jerks[i]
    end
    @test first(at_time(start, pr, nextfloat(edges[3]))).a == eps(edges[3]) * 1e13
    @test first(at_time(start, pr, prevfloat(edges[3]))).a == 0
    tiny_end = Profile([1., 1e-17], [0., 1e17])
    for t in (1., 2., Inf)
        @test first(at_time(start, tiny_end, t)) == last(integrate_profile(start, tiny_end))
    end
    for T in (Float32, Float64)
        pr = Profile(T[0.37, 0.23, 0.14], T[2, -1, 0.3])
        last_state = last(integrate_profile(PVA(T(0), T(0), T(0)), pr))
        t, p, v, a, _ = sample_profile(PVA(T(0), T(0), T(0)), pr; dt=0.001)
        @test t[end] == last(phase_boundaries(pr))
        @test PVA(p[end], v[end], a[end]) == last_state
    end
end
