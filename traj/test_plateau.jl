using Test
using .JuliaFunTraj

@testset "A single acceleration plateau without a zero crossing" begin
    # The old seven-phase residual insisted on zero acceleration in the
    # middle. It took 2.5265 s on this 0.965 s command. Reflect both time
    # and sign to check the first/last cap and both jerk polarities.
    for dir in (-1,1), backward in (false,true)
        s = PVA(0., 0.4, -0.4)
        times = [0.03, 0.415, 0.12, 0.4]
        js = [2., -4., 0., 2.]
        if backward
            g = last(integrate_profile(s, Profile(times, js)))
            s = PVA(g.p, -g.v, g.a)
            times = reverse(times)
            js = -reverse(js)
        end
        lim = Limits(3., -3., 2., -2., maximum(dir .* js), minimum(dir .* js))
        start = PVA(dir*s.p, dir*s.v, dir*s.a)
        goal = last(integrate_profile(start, Profile(times, dir .* js)))
        tr = solve_totg(start, goal, lim; brake=false)
        @test tr.feasible && within_limits(tr, lim; tol=1e-10)
        @test maximum(endpoint_error(tr, goal)) < 1e-10
        @test profile_duration(tr.profile) ≈ 0.965 atol=1e-10
        @test tr.case == (backward ? 7 : 6)
        @test tr.polarity == (backward ? -dir : dir)
        @test all(k -> dir*k.a < 0, tr.knots)
        @test tr.knots == integrate_profile(start, tr.profile)
    end
end

@testset "Two acceleration caps with and without a speed plateau" begin
    for side in (-1,1), cruise in (0.,0.75), T in (Float32,Float64)
        s = PVA(T(0), T(0.1side), T(0.5side))
        vmax = T(iszero(cruise) ? 2. : 1.0375)
        lim = Limits{T}(vmax,-vmax,1.,-1.,2.,-2.)
        # The jerk ramp from +1 to -1 reaches a speed of 1.0375 at
        # its midpoint. A coast there also pins the velocity bound.
        pr = Profile(T[0.25,0.5,0.5,cruise,0.5,0.5,0.25],
                     side .* T[2,0,-2,0,-2,0,2])
        goal = last(integrate_profile(s,pr))
        tr = solve_totg(s,goal,lim; brake=false)
        @test tr.feasible && within_limits(tr,lim;tol=1e-6)
        @test maximum(endpoint_error(tr,goal)) < 1e-6
        @test profile_duration(tr.profile) ≈ 2.5+cruise atol=1e-6
        @test peak_states(tr).a_max ≈ 1. atol=1e-6
        @test peak_states(tr).a_min ≈ -1. atol=1e-6
        if T == Float64
            @test tr.case == (iszero(cruise) ? 2 : 1)
            @test tr.polarity == side
        end
    end
end

@testset "A nearly zero plateau does not magnify speed roundoff" begin
    s = PVA(2.0953131657383723, -3.7786182840036138, -0.208283131501249)
    g = PVA(-5.114496520760096, -4.964090857436564, -1.8262661002330929)
    for cap in (0., 1e-16, 1e-12, 1e-8)
        lim = Limits(0.7103448996170332, -5.6744357570535975, cap, -2.0013074249599963,
                     1.8570300802740443, -4.168218741938434)
        tr = solve_totg(s, g, lim; brake=false)
        @test tr.feasible && within_limits(tr, lim; tol=1e-10)
        @test maximum(endpoint_error(tr, g)) < 1e-9
        @test profile_duration(tr.profile) < 1.643
    end
end

@testset "Later jerk-only roots remain candidates after a bound violation" begin
    # The same endpoints give three positive widths of the inner pulse.
    # The 0.710 and 0.801 s solutions both exceed the lower acceleration
    # limit. The third stays inside the box, without a plateau.
    for dir in (-1.,1.)
        start = PVA(0.,dir*0.3155858834416127,-dir*1.3096404569666547)
        j1, j2 = dir*4.664395738107664, -dir*2.232563521603223
        witness = Profile([0.1856639919205105,0.6232136445199704,0.149090348740568],
                          [j1,j2,j1])
        target = last(integrate_profile(start,witness))
        limits = Limits(0.9,-0.9,dir>0 ? 0. : 1.875,dir>0 ? -1.875 : 0.,max(j1,j2),min(j1,j2))
        tr = solve_totg(start,target,limits; brake=false)
        @test tr.feasible && within_limits(tr,limits;tol=1e-10)
        @test maximum(endpoint_error(tr,target)) < 1e-10
        @test profile_duration(tr.profile) ≈ profile_duration(witness) atol=1e-10
        # Relaxing the cap makes the earliest root feasible again.
        relaxed = Limits(0.9,-0.9,2.1,-2.1,max(j1,j2),min(j1,j2))
        early = solve_totg(start,target,relaxed; brake=false)
        @test early.feasible && within_limits(early,relaxed)
        @test profile_duration(early.profile) ≈ 0.7101278057309005 atol=1e-10
    end
end
