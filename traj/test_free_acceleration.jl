using Test
using .JuliaFunTraj

@testset "Specified velocity and free terminal acceleration" begin
    lim = Limits(3.,-3.,2.,-2.,1.,-1.)
    s = PVA(0.,0.,0.)
    goal = PVA(1/6,.5,NaN)
    old = solve_totg(s,goal,lim)
    @test old.feasible && abs(last(old.knots).a) < 1e-10
    @test profile_duration(old.profile) > 2.5
    fast = solve_totg(s,goal,lim;free_acceleration=true)
    @test fast.feasible && within_limits(fast,lim)
    @test profile_duration(fast.profile) ≈ 1.
    @test last(fast.knots).a ≈ 1.
    @test endpoint_within_tol(fast,goal)
    @test solve_totg_timed(s,goal,lim,profile_duration(fast.profile);base=fast,
                           free_acceleration=true) === fast
    for t in (.5,1-1e-8)
        @test_throws ArgumentError solve_totg_timed(s,goal,lim,t;base=fast,free_acceleration=true)
    end
    for duration in (1.,1.1,2.,2.5,4.,10.)
        r = solve_totg_timed(s,goal,lim,duration;free_acceleration=true)
        @test r.feasible && within_limits(r,lim)
        @test profile_duration(r.profile) ≈ duration atol=1e-10
        @test last(r.knots).v ≈ goal.v atol=1e-10
        @test last(r.knots).p ≈ goal.p atol=1e-10
    end
    @test !solve_totg_timed(s,goal,lim,2.;base=fast,free_acceleration=true,sync_mode=SyncWait).feasible
    from_old = solve_totg_timed(s,goal,lim,2.;base=old,free_acceleration=true)
    @test from_old.feasible && profile_duration(from_old.profile) ≈ 2.
    @test_throws ArgumentError solve_totg_timed(s,PVA(1/6,.6,NaN),lim,2.;
                                                free_acceleration=true,base=fast)
    @test !solve_totg(s,PVA(1.,3.01,NaN),lim;free_acceleration=true,brake=false).feasible
    # The switch has no effect on fully prescribed or position-only targets.
    for g in (PVA(1.,0.,0.),PVA(1.,NaN,NaN),PVA(1.,NaN,.5))
        fixed = solve_totg(s,g,lim)
        optional = solve_totg(s,g,lim;free_acceleration=true)
        @test optional.profile.times == fixed.profile.times
        @test optional.profile.jerks == fixed.profile.jerks
    end
    start = PVA(3.,1.,.25)
    same = solve_totg(start,PVA(3.,1.,NaN),lim;free_acceleration=true)
    @test same.feasible && iszero(profile_duration(same.profile))
    @test last(same.knots) == start
end

@testset "Acceleration cap, velocity cruise, one-sided bounds and short ramps" begin
    s = PVA(0.,0.,0.)
    for sign in (-1,1)
        for (goal,lim,dt,accel) in (
            (PVA(sign*13/12,sign*2.,NaN),Limits(3.,-3.,2.,-2.,2.,-2.),1.5,sign*2.),
            (PVA(sign*23/6,sign*.5,NaN),Limits(1.,-1.,1.,-1.,1.,-1.),5.,-sign*1.))
            r = solve_totg(s,goal,lim;free_acceleration=true,brake=false)
            @test r.feasible && within_limits(r,lim;tol=1e-8)
            @test endpoint_within_tol(r,goal;atol=1e-9)
            @test profile_duration(r.profile) ≈ dt atol=1e-8
            @test last(r.knots).a ≈ accel atol=1e-8
        end
        for dt in (1e-12,1e-9,1e-6,1e-3,.1)
            lim = Limits(2.,-2.,2.,-2.,1.,-1.)
            goal = PVA(sign*dt^3/6,sign*dt^2/2,NaN)
            r = solve_totg(s,goal,lim;free_acceleration=true)
            @test r.feasible
            @test profile_duration(r.profile) ≈ dt rtol=1e-9
            @test last(r.knots).p ≈ goal.p rtol=1e-8
            @test last(r.knots).v ≈ goal.v rtol=1e-8
        end
    end
    for (start,goal,lim,time) in (
            (PVA(0.,0.,1.),PVA(2/3,1.5,NaN),Limits(3.,0.,2.,1.,1.,-1.),1.),
            (PVA(0.,1.,0.),PVA(11/6,.5,NaN),Limits(2.,0.,0.,-2.,1.,-1.),2.),
            (PVA(0.,0.,1.),PVA(.5,1.,NaN),Limits(3.,0.,1.,1.,1.,-1.),1.),
            (PVA(0.,.5,0.),PVA(1.,.5,NaN),Limits(.5,.5,1.,-1.,1.,-1.),2.))
        r=solve_totg(start,goal,lim;free_acceleration=true,brake=false)
        @test r.feasible && within_limits(r,lim)
        @test profile_duration(r.profile) ≈ time
        @test endpoint_within_tol(r,goal)
    end
end

@testset "Free terminal acceleration preserves hard speed and precision boundaries" begin
    start = PVA(0.,.99,.5)
    lim = Limits(1.,-1.,1.,-1.,1.,-1.)
    @test feasibility_code(start.v,start.a,lim) == 5
    goal = PVA(.99*.01+.25*.01^2-.01^3/6,.99+.5*.01-.5*.01^2,NaN)
    r = solve_totg(start,goal,lim;free_acceleration=true)
    @test r.feasible && within_limits(r,lim;tol=1e-10)
    @test profile_duration(r.profile) ≈ .01 atol=1e-10
    @test !solve_totg(start,PVA(2.,.5,NaN),lim;free_acceleration=true,brake=false).feasible
    # A rounded velocity cap can become lower than any achievable peak.
    for p in (1.,-1.)
        s = PVA(0.,p*.875,p*.5)
        limits = p>0 ? Limits(1-5e-8,-1.,1.,-1.,1.,-1.) : Limits(1.,-1+5e-8,1.,-1.,1.,-1.)
        target = PVA(p*(.875+.25-1/6),p*.875,NaN)
        @test !solve_totg(s,target,limits;free_acceleration=true,brake=false).feasible
    end
    for T in (Float16,Float32)
        s = PVA{T}(0,0,0)
        g = PVA{T}(.5,1,NaN)
        box = Limits{T}(3,-3,2,-2,2,-2)
        r = solve_totg(s,g,box;free_acceleration=true)
        @test r.feasible && eltype(r.profile.times) === Float64
        @test endpoint_within_tol(r,g) && within_limits(r,box)
    end
    # Regression for loss of precision on a small lower acceleration cap.
    s = PVA(-1.0609901895639595,5.653309340301393,1.1011688391273942)
    g = PVA(8.80321602402477,7.711352375849302,NaN)
    box = Limits(8.608272485994956,-.8969201101456543,2.8001416434323936,-1e-8,
                 4.592113176401355,-2.8405778650654874)
    r = solve_totg(s,g,box;free_acceleration=true,brake=false)
    @test endpoint_within_tol(r,g;atol=1e-11)
    @test r.feasible && within_limits(r,box;tol=1e-10)

    # With a negative radicand in the peak equation, a clamped square root
    # used to select a spurious zero peak and miss speed by 5.44e-7.
    s = PVA(1.7251698738347239,-2.292332693960727,2.3365668085062343)
    g = PVA(.4218224937003777,-1.650552039460587,NaN)
    box = Limits(-1.5662118010072945,-2.342332693960727,2.386566808506234,
                 -.5940912593621203,.5541421595665392,-4.310326774767557)
    r = solve_totg(s,g,box;free_acceleration=true,brake=false)
    @test r.feasible && profile_duration(r.profile) <= .7220930831326638
    @test endpoint_within_tol(r,g;atol=1e-11)
    @test within_limits(r,box;tol=1e-10)
end

@testset "Axis and waypoint flags propagate the actual terminal acceleration" begin
    start = PVA(0.,0.,0.)
    a,b = PVA(1/6,.5,NaN),PVA(4/3,2.,NaN)
    box = Limits(3.,-3.,2.,-2.,1.,-1.)
    starts, goals, limits = [start,start],[a,b],[box,box]
    for free in (true,[true,true],[1,1])
        sync = synchronize_axes(starts,goals,limits;free_acceleration=free)
        @test sync.duration ≈ 2.
        for (r,g) in zip(sync.trajectories,goals)
            @test profile_duration(r.profile) ≈ 2.
            @test r.feasible && endpoint_within_tol(r,g;atol=1e-9)
            @test within_limits(r,box;tol=1e-8)
        end
    end
    phase = synchronize_phase(starts,goals,limits;free_acceleration=true)
    @test phase.duration ≈ 2.
    @test all(r->r.feasible,phase.trajectories)
    pair = synchronize_axes(starts,[a,a],limits;free_acceleration=[true,false],sync=false)
    @test profile_duration(pair.trajectories[1].profile) ≈ 1.
    @test profile_duration(pair.trajectories[2].profile) > 2.5
    @test abs(last(pair.trajectories[2].knots).a) < 1e-10
    @test isempty(blocked_duration_intervals(start,a,box;free_acceleration=true,n_samples=6))
    for invalid in ([true],[0,2],[:x,:y], [1,NaN])
        @test_throws ArgumentError synchronize_axes(starts,goals,limits;free_acceleration=invalid)
        @test_throws ArgumentError synchronize_phase(starts,goals,limits;free_acceleration=invalid)
    end

    limits2 = map(v->fill(v,1,2),(3.,-3.,2.,-2.,1.,-1.))
    waypoints = reshape([1/6,.5,NaN,0.,0.,1.,1.,0.,0.,0.],1,5,2)
    plan,durations,samples = topico(zeros(1,3),waypoints,limits2...;
                                    free_acceleration=[true false],ts_rollout=.1)
    @test durations ≈ [1. 1.]
    first_end = last(plan[1].trajectories[1].knots)
    @test first_end == first(plan[2].trajectories[1].knots)
    @test first_end.a ≈ 1.
    @test last(plan[2].trajectories[1].knots) == PVA(1.,1.,0.)
    @test samples.A[1][findfirst(==(1.),samples.t)] ≈ 1.
    @test samples.P[1][end] ≈ 1.
    for invalid in (ones(2,1),[true,true],[1 2],[NaN 1])
        @test_throws ArgumentError topico(zeros(1,3),waypoints,limits2...;free_acceleration=invalid)
    end
    # Motion of the waypoint is applied in position only.
    moving = reshape([1/6-.1,.5,NaN,.1,0.],1,5,1)
    moving_plan,t,_ = topico(zeros(1,3),moving,map(x->x[:,1:1],limits2)...;
                             free_acceleration=true,ts_rollout=0)
    @test only(t) ≈ 1.
    @test last(moving_plan[1].trajectories[1].knots).p ≈ 1/6

    # Promotion must include the whole synchronized result, including
    # fully specified axes, so no optimized duration gets rounded back.
    x = PVA{Float32}(0,0,0)
    v = PVA{Float32}(.5,1,NaN32)
    l = Limits{Float32}(3,-3,2,-2,2,-2)
    coupled = synchronize_axes([x,x],[v,x],[l,l];free_acceleration=[true,false])
    @test coupled.duration isa Float64 && isfinite(coupled.duration)
    @test all(r->eltype(r.profile.times) === Float64,coupled.trajectories)
    legacy = solve_totg(x,v,l)
    @test eltype(legacy.profile.times) === Float32
    @test solve_totg_timed(x,v,l,profile_duration(legacy.profile);base=legacy,
                           free_acceleration=true) === legacy
    extended = solve_totg_timed(x,v,l,4.;base=legacy,free_acceleration=true)
    @test extended.feasible && eltype(extended.profile.times) === Float64
    @test profile_duration(extended.profile) ≈ 4.
    goals32 = reshape(Float32[.5,1,NaN32,0,0],1,5,1)
    box32 = map(v->fill(Float32(v),1,1),(3,-3,2,-2,2,-2))
    mixed,duration,_=topico(zeros(Float32,1,3),goals32,box32...;
                            free_acceleration=true,ts_rollout=0)
    @test eltype(duration) === Float64 && mixed[1].trajectories[1].feasible
end

@testset "Retime an existing recovery without modifying the prefix" begin
    box = Limits(1.,-1.,1.,-1.,1.,-1.)
    for s in (PVA(0.,.99,.5),PVA(.1483328168568286,1.0743492980699472,.037664263734935303),
              PVA(-.5805860281789689,1.6032309233876199,.4598500846478366))
        prefix,recovered = brake_to_feasible(s,box)
        duration = profile_duration(prefix)+.75
        g = PVA(recovered.p+recovered.v*.75+recovered.a*.75^2/2-.5*.75^3/6,
                recovered.v+recovered.a*.75-.5*.75^2/2,NaN)
        base = solve_totg(s,g,box;free_acceleration=true)
        @test base.feasible && !within_limits(base,box)
        @test profile_duration(base.profile) <= duration+1e-7
        frozen = copy(base.profile.times)
        tr = solve_totg_timed(s,g,box,duration;base,free_acceleration=true)
        @test tr.feasible && endpoint_within_tol(tr,g;atol=1e-9)
        @test profile_duration(tr.profile) ≈ duration
        @test base.profile.times == frozen
        k = length(prefix.times)
        @test tr.profile.jerks[1:k] == prefix.jerks
        @test tr.profile.times[1:k-1] == prefix.times[1:k-1]
        @test tr.profile.times[k] >= prefix.times[k]
        @test solve_totg_timed(s,g,box,profile_duration(tr.profile);
                               base=tr,free_acceleration=true) === tr
    end
    s = PVA(0.,.99,.5)
    g = PVA(2.,.5,NaN)
    r = solve_totg_timed(s,g,box,5.;free_acceleration=true)
    @test r.feasible && profile_duration(r.profile) ≈ 5.
    @test endpoint_within_tol(r,g)
end
