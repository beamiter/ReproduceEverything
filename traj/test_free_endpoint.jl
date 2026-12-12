using Test
using .JuliaFunTraj

@testset "First arrival at position-only and free-velocity targets" begin
    z = PVA(0.,0.,0.)
    lim = Limits(3.,-3.,2.,-2.,1.,-1.)
    for dir in (-1,1), distance in (1e-50,1e-20,1e-12,1e-8,0.1,1.)
        target = PVA(dir*distance,NaN,NaN)
        first_hit = solve_totg(z,target,lim)
        # Integrate the maximum signed jerk until the first position hit.
        t = cbrt(6distance)
        @test first_hit.feasible && within_limits(first_hit,lim)
        @test profile_duration(first_hit.profile) ≈ t
        @test last(first_hit.knots).p ≈ target.p
        @test last(first_hit.knots).v ≈ dir*t^2/2
        @test last(first_hit.knots).a ≈ dir*t
        @test endpoint_error(first_hit,target)[2:3] == (0.,0.)
        @test endpoint_within_tol(first_hit,target;atol=1e-12)
        @test_throws ArgumentError solve_totg_timed(z,target,lim,t/2;base=first_hit)
        delayed = solve_totg_timed(z,target,lim,1.5t;base=first_hit)
        @test delayed.feasible && within_limits(delayed,lim)
        @test last(delayed.knots).p ≈ target.p
        @test profile_duration(delayed.profile) ≈ 1.5t
        # With a fixed final a=0, two symmetric pulses of width cbrt(d)
        # replace the single jerk pulse. The final speed remains free.
        flat = PVA(dir*distance,NaN,0.)
        ramp = solve_totg(z,flat,lim)
        @test ramp.feasible && within_limits(ramp,lim)
        @test profile_duration(ramp.profile) ≈ 2cbrt(distance)
        @test last(ramp.knots).p ≈ flat.p
        @test last(ramp.knots).v ≈ dir*cbrt(distance)^2
        @test last(ramp.knots).a ≈ 0. atol=1e-14
    end
    for dir in (-1.,1.)
        for (d, t) in ((3.,2.6578988337129745),(4.,3.042012568341142),(8.,4.398717474235545))
            goal = PVA(dir*d,NaN,NaN)
            tr = solve_totg(z,goal,lim)
            @test tr.feasible && within_limits(tr,lim;tol=1e-10)
            @test endpoint_within_tol(tr,goal;atol=1e-10)
            @test profile_duration(tr.profile) ≈ t atol=1e-9
            @test last(tr.knots).v ≈ dir*3
        end
        coasting = PVA(1.,3dir,0.)
        at_limit = solve_totg(coasting,PVA(1+6dir,NaN,NaN),lim)
        @test at_limit.feasible && profile_duration(at_limit.profile)==2
        moving = PVA(1.,0.3dir,-0.1dir)
        already = solve_totg(moving,PVA(1.,NaN,NaN),lim)
        @test already.feasible && iszero(profile_duration(already.profile))
        @test last(already.knots)==moving
    end
    # A NaN in the result is not excused by a free component of the goal.
    broken = TrajectoryResult(Profile([0.],[0.]),[z,PVA(0.,NaN,0.)],0,1,true)
    @test !endpoint_within_tol(broken,PVA(0.,NaN,NaN))
end

@testset "One-sided acceleration and time-synchronized partial targets" begin
    for dir in (-1,1)
        s = PVA(0.,0.,0.5dir)
        lim = dir>0 ? Limits(2.,0.,1.,0.5,2.,-2.) : Limits(0.,-2.,-0.5,-1.,2.,-2.)
        pr = Profile([0.25,0.25,0.25,2.75],dir .* [2.,0.,-2.,0.])
        terminal = last(integrate_profile(s,pr))
        @test terminal.v == 2dir
        goal = PVA(terminal.p,NaN,NaN)
        base = solve_totg(s,goal,lim)
        @test base.feasible && within_limits(base,lim;tol=1e-10)
        @test endpoint_within_tol(base,goal;atol=1e-10)
        @test profile_duration(base.profile) ≈ 3.5 atol=1e-10
    end
    lim = Limits(3.,-3.,2.,-2.,1.,-1.)
    starts = [PVA(0.,0.,0.),PVA(0.,0.,0.),PVA(0.,0.,0.)]
    goals = [PVA(0.1,NaN,NaN),PVA(-0.3,NaN,0.),PVA(4.,0.,0.)]
    together = synchronize_axes(starts,goals,fill(lim,3))
    @test isfinite(together.duration)
    for (tr,g) in zip(together.trajectories,goals)
        @test tr.feasible && within_limits(tr,lim;tol=1e-8)
        @test endpoint_within_tol(tr,g;atol=1e-8)
        @test profile_duration(tr.profile) ≈ together.duration
    end
    sample = sample_trajectory([together];dt=0.03)
    @test last.(sample.P) ≈ [g.p for g in goals] atol=1e-8
    # Explicit waiting still requires a stationary endpoint.
    @test !solve_totg_timed(starts[1],goals[1],lim,3.;sync_mode=SyncWait).feasible
end

@testset "Reusing a solve verifies states, limits and commands" begin
    z = PVA(0.,0.,0.)
    lim = Limits(3.,-3.,2.,-2.,1.,-1.)
    g = PVA(1.,0.,0.)
    base = solve_totg(z,g,lim)
    t = profile_duration(base.profile)
    @test solve_totg_timed(z,g,lim,t;base) === base
    for elapsed in (t,t+1.)
        @test_throws ArgumentError solve_totg_timed(z,PVA(4.,0.,0.),lim,elapsed;base)
        @test_throws ArgumentError solve_totg_timed(PVA(0.,0.1,0.2),g,lim,elapsed;base)
        @test_throws ArgumentError solve_totg_timed(z,g,Limits(0.1,-0.1,0.2,-0.2,0.5,-0.5),elapsed;base)
    end
    for modify in (x -> pop!(x.profile.jerks), x -> (x.profile.jerks[1]=0.),
                   x -> (x.profile.times[1]=Inf), x -> (x.knots[2]=z), x -> pop!(x.knots))
        stale = deepcopy(base)
        modify(stale)
        @test_throws ArgumentError solve_totg_timed(z,g,lim,t;base=stale)
        sr = SyncResult([stale],t)
        @test_throws ArgumentError sample_trajectory([sr])
        @test_throws ArgumentError position_extrema(sr,[1.])
    end
    @test base.knots==integrate_profile(z,base.profile)
    outside = PVA(0.,4.5,0.3)
    braked = solve_totg(outside,g,lim)
    @test braked.feasible && !within_limits(braked,lim)
    @test solve_totg_timed(outside,g,lim,profile_duration(braked.profile);base=braked) === braked
    # A coast outside the box is not a recovery prefix.
    coast = Profile([1.],[0.])
    fake = TrajectoryResult(coast,integrate_profile(outside,coast),0,1,true)
    @test_throws ArgumentError solve_totg_timed(outside,last(fake.knots),lim,1.;base=fake)
    for d in (1e-8,1e-12,1e-20)
        rest_goal=PVA(d,0.,0.)
        rest=solve_totg(z,rest_goal,lim)
        @test_throws ArgumentError solve_totg_timed(z,rest_goal,lim,profile_duration(rest.profile)/2;base=rest)
    end
end

@testset "Near-zero cap chooses the accurate hold" begin
    s = PVA(0.5645118035952923,-0.8799865372966487,-0.3729881034655609)
    g = PVA(-1.9352547812474659,NaN,-1.8470641467173536)
    l = Limits(0.05831043767731066,-2.316860978159934,1e-8,-1.900591030999621,
               3.8736454907180393,-3.1973576410851696)
    tr = solve_totg(s,g,l;brake=false)
    @test tr.feasible && within_limits(tr,l;tol=1e-12)
    @test endpoint_within_tol(tr,g;atol=1e-12)
end

@testset "A finite goal can precede a future excursion" begin
    l = Limits(1.,-1.,2.,-2.,1.,-1.)
    for dir in (-1.,1.)
        s = PVA(0.,0.9dir,dir)
        @test feasibility_code(s.v,s.a,l)!=0x00
        for d in (0.005,0.05,0.08,0.1)
            g = PVA(dir*d,NaN,NaN)
            early = solve_totg(s,g,l)
            @test early.feasible && within_limits(early,l;tol=1e-12)
            @test endpoint_within_tol(early,g;atol=1e-12)
            @test profile_duration(early.profile)<0.11
            @test early.knots==solve_totg(s,g,l;brake=false).knots
        end
    end
end
