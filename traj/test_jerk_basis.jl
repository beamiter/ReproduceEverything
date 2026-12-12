using .JuliaFunTraj, Test, Random

@testset "Jerk coordinate reconstruction and time-weighted orthogonality" begin
    rng=MersenneTwister(744)
    for n in (3,4,9,15)
        times = .1 .+ rand(rng,n)
        b = JerkBasis(times)
        @test jerk_dimension(b) == n-3
        @test b.times == times && b.times !== times
        s = [PVA(randn(rng),randn(rng),randn(rng)) for _ in 1:2]
        g = [PVA(randn(rng),randn(rng),randn(rng)) for _ in 1:2]
        baseline = jerk_plan(b,s,g)
        coords = randn(rng,2,n-3)
        result = jerk_plan(b,s,g,coords)
        @test result.duration == sum(times)
        @test jerk_coordinates(b,result) ≈ coords atol=1e-10
        @test maximum(abs,jerk_coordinates(b,baseline);init=0.) <= 1e-10
        raw = randn(rng,2,n)
        projected = jerk_plan(b,s,g,jerk_coordinates(b,raw))
        for i in 1:2
            pr = result.trajectories[i]
            @test pr.profile.times !== b.times
            @test endpoint_within_tol(pr,g[i];atol=2e-10)
            @test first(pr.knots)==s[i]
            @test endpoint_within_tol(projected.trajectories[i],g[i];atol=2e-10)
            j = pr.profile.jerks
            base = baseline.trajectories[i].profile.jerks
            energy(y) = sum(times .* abs2.(y))/sum(times)
            @test energy(j) ≈ energy(base)+sum(abs2,coords[i,:]) atol=1e-10
            @test sum(times.*base.*(j-base)) ≈ 0 atol=1e-10
            difference = projected.trajectories[i].profile.jerks-raw[i,:]
            @test sum(times.*difference.*(j-base)) ≈ 0 atol=1e-10
        end
    end
end

@testset "A continuous speed maximum can limit all axes" begin
    # For this null-space motion the speeds at knots are ±0.5 or zero.
    # Interior extrema reach ±2/3, so a cap of 0.6 permits fraction 0.9.
    b = JerkBasis(4,4.)
    s = fill(PVA(0.,0.,0.),2)
    c = jerk_coordinates(b,[1. -3. 3. -1.; .25 -.75 .75 -.25])
    p = jerk_plan(b,s,s,c)
    box = Limits(.6,-.6,3.,-3.,4.,-4.)
    @test maximum(abs(x.v) for x in p.trajectories[1].knots)<.6
    @test peak_states(p.trajectories[1]).v_max ≈ 2/3
    @test !within_limits(p.trajectories[1],box)
    @test within_limits(p.trajectories[2],box)
    limited = bounded_jerk_plan(b,s,s,[box,box],c;tol=0)
    @test limited.fraction ≈ .9 atol=1e-13
    @test limited.fraction < limited.upper_fraction <= limited.fraction+1e-13
    @test all(t->within_limits(t,box),limited.segment.trajectories)
    @test jerk_coordinates(b,limited.segment) ≈ .9c
    @test all(t->endpoint_within_tol(t,s[1];atol=1e-12),limited.segment.trajectories)
    @test !within_limits(jerk_plan(b,s,s,.90001c).trajectories[1],box)
    smaller = bounded_jerk_plan(b,s,s,[box,box],.5c)
    @test smaller.fraction == smaller.upper_fraction == 1.
    @test jerk_coordinates(b,smaller.segment) ≈ .5c
    shifted = bounded_jerk_plan(b,s,s,[box,box],c;tol=0,reference=.5c)
    @test shifted.fraction ≈ .8 atol=1e-13
    @test jerk_coordinates(b,shifted.segment) ≈ .9c
end

@testset "Jerk basis inputs, ownership and infeasible references" begin
    b = JerkBasis(5,2.)
    s = [PVA(0.,0.,0.)]
    g = [PVA(1.,0.,0.)]
    c = zeros(1,2)
    lim = [Limits(1.,-1.,1.,-1.,.01,-.01)]
    for invalid in ([1.,1.],[1.,0.,1.],[1.,NaN,1.],[-1.,1.,2.],[1.,Inf,2.],[1e-100,1e-100,1.])
        @test_throws ArgumentError JerkBasis(invalid)
    end
    @test_throws ArgumentError JerkBasis(2,1.)
    @test_throws ArgumentError JerkBasis(3,0.)
    @test_throws DimensionMismatch jerk_plan(b,s,g,zeros(2,1))
    @test_throws DimensionMismatch jerk_plan(b,s,[g;g])
    @test_throws ArgumentError jerk_plan(b,s,[PVA(1.,NaN,0.)])
    @test_throws ArgumentError jerk_plan(b,s,g,fill(Inf,1,2))
    @test_throws ArgumentError jerk_coordinates(b,fill(NaN,1,5))
    @test_throws DimensionMismatch jerk_coordinates(b,zeros(1,3))
    @test_throws DimensionMismatch bounded_jerk_plan(b,s,g,[lim;lim],c)
    @test_throws ArgumentError bounded_jerk_plan(b,s,g,lim,c)
    @test_throws ArgumentError bounded_jerk_plan(b,s,g,lim,c;tol=Inf)
    @test_throws ArgumentError bounded_jerk_plan(b,s,g,lim,c;iterations=0)
    plan = jerk_plan(b,s,g)
    @test all(iszero,c)
    @test size(jerk_coordinates(b,plan)) == (1,2)
    @test_throws ArgumentError jerk_coordinates(JerkBasis(5,2.01),plan)
    plan.trajectories[1].profile.jerks[1]+=1.
    @test_throws ArgumentError jerk_coordinates(b,plan)
    b.times[1]*=2
    @test_throws ArgumentError jerk_plan(b,s,g)
end
