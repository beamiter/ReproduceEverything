using Test, Random
using .JuliaFunTraj

@testset "Forward viability and exact brake recovery" begin
    lim = Limits(1., -1., .5, -.5, 2., -2.)
    @test feasibility_code(1., -.3, lim) == 0x00
    @test feasibility_code(-1., .3, lim) == 0x00
    @test feasibility_code(1., -.3, lim; direction=:backward) == 0x08
    @test feasibility_code(-1., .3, lim; direction=:backward) == 0x07
    for s in (PVA(0., 6., 0.), PVA(0., -6., 0.), PVA(0., 1.01, -.3),
              PVA(0., -1.01, .3), PVA(0., 0., .9), PVA(0., 0., -.9))
        pr, st = brake_to_feasible(s, lim)
        @test feasibility_code(st.v, st.a, lim) == 0x00
        actual = last(integrate_profile(s, pr))
        @test actual.p ≈ st.p atol=1e-10
        @test actual.v ≈ st.v atol=1e-10
        @test actual.a ≈ st.a atol=1e-10
        @test all(lim.j_min .<= pr.jerks .<= lim.j_max)
    end
    for s in (PVA(0., 1., -.3), PVA(0., -1., .3))
        pr, st = brake_to_feasible(s, lim)
        @test profile_duration(pr) == 0
        @test st == s
    end
    s = PVA(0., 6., 0.)
    full, _ = brake_to_feasible(s, lim)
    @test full.times ≈ [.25, 9.75, .25]
    for budget in 0:3
        pr, st = brake_to_feasible(s, lim; max_phases=budget)
        @test count(>(0), pr.times) <= budget
        @test all(isfinite, (st.p, st.v, st.a))
        @test profile_duration(pr) <= profile_duration(full)
        if budget == 0
            @test st == s
        elseif budget == 3
            @test feasibility_code(st.v, st.a, lim) == 0x00
        else
            @test feasibility_code(st.v, st.a, lim) != 0x00
        end
    end
    @test_throws ArgumentError brake_to_feasible(s, lim; max_phases=-1)
    for invalid in (NaN, Inf, -Inf)
        @test_throws ArgumentError feasibility_code(invalid, 0., lim)
        @test_throws ArgumentError feasibility_code(0., invalid, lim)
        @test_throws ArgumentError brake_to_feasible(PVA(invalid, 0., 0.), lim)
        @test_throws ArgumentError brake_to_feasible(PVA(0., invalid, 0.), lim)
        @test_throws ArgumentError brake_to_feasible(PVA(0., 0., invalid), lim)
    end
    @test_throws ArgumentError feasibility_code(0., 0., lim; slack=Inf)
    @test_throws ArgumentError feasibility_code(0., 0., lim; direction=:invalid)

    # Zero acceleration authority cannot recover overspeed. Keep failure visible.
    powerless = Limits(1., -1., 0., 0., 2., -2.)
    pr, st = brake_to_feasible(s, powerless)
    @test feasibility_code(st.v, st.a, powerless) != 0x00
    @test profile_duration(pr) == 0
    @test !solve_totg(s, PVA(1., 0., 0.), powerless).feasible
end

@testset "Seeded brake integration and viability" begin
    rng = MersenneTwister(731)
    for _ in 1:1_000
        lim = Limits(.1+3rand(rng), -.1-3rand(rng), .1+2rand(rng),
            -.1-2rand(rng), .1+8rand(rng), -.1-8rand(rng))
        s = PVA(0., rand(rng)*12-6, rand(rng)*6-3)
        before = feasibility_code(s.v, s.a, lim)
        pr, st = brake_to_feasible(s, lim)
        @test feasibility_code(st.v, st.a, lim; slack=1e-10) == 0x00
        actual = last(integrate_profile(s, pr))
        @test actual.p ≈ st.p atol=1e-9
        @test actual.v ≈ st.v atol=1e-9
        @test actual.a ≈ st.a atol=1e-9
        @test count(>(0), pr.times) <= 4
        if before == 0x00
            @test profile_duration(pr) == 0
        end
    end
end
