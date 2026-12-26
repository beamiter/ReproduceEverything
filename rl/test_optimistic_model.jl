@testset "R-MAX threshold, terminal mass and plan invalidation" begin
    m = OptimisticModel(2,1;known_after=2,discount=0.5)
    first = optimistic_plan!(m)
    @test !first.reused && first.values==[2.,2.]
    first.q[1,1] = -100
    first.policy[1] = 0
    first.values[2] = -1
    @test select_action(m,1)==1
    @test optimistic_update!(m,1,1,1,2,false)
    partial = optimistic_plan!(m)
    @test partial.reused && partial.q==[2. 2.] && partial.values==[2.,2.]
    @test optimistic_update!(m,1,1,0,nothing,true)
    known = optimistic_plan!(m)
    @test !known.reused && known.values==[1.,2.]
    @test optimistic_update!(m,Transition(2,1,0.5,2,true))
    @test optimistic_update!(m,2,1,0.5,nothing,true)
    # Half the visits to (1,1) terminate. Only the other half see V(2).
    result = optimistic_plan!(m)
    @test result.values==[0.625,0.5]
    @test result.q[1,1]==0.5+0.5*0.5*0.5
    @test !optimistic_update!(m,1,1,-1,1,false)
    @test optimistic_plan!(m).reused
    @test m.counts==[2 2] && m.successors[:,1,1]==[0,1]
    @test known.values==[1.,2.]  # old snapshots have independent storage
end

@testset "MBIE-EB bonus decay, clipping and stochastic transitions" begin
    m = OptimisticModel(1,1;algorithm=:mbie_eb,discount=0.5,beta=0.4)
    for n in 1:16
        @test optimistic_update!(m,1,1,0.25,1,iseven(n))
        result = optimistic_plan!(m)
        @test !result.reused
        @test result.residual <= 1e-10
        @test result.values[1] ≈ (0.25+0.4/sqrt(n))/(1-0.5*cld(n,2)/n) atol=3e-10
        @test optimistic_plan!(m).reused
    end
    clipped = OptimisticModel(1,1;algorithm=:mbie_eb,discount=0.0,beta=2)
    for i in 1:5
        optimistic_update!(clipped,1,1,0,nothing,true)
        @test optimistic_plan!(clipped).q[1,1]==min(1.,2/sqrt(i))
    end
    # Fresh random empirical models with explicit missing terminal mass.
    rng = MersenneTwister(123)
    for trial in 1:8
        model = OptimisticModel(3,2;algorithm=:mbie_eb,beta=0,discount=0.8)
        rewards = zeros(2,3)
        p = zeros(3,2,3)
        for a in 1:2, s in 1:3, i in 1:8
            y = rand(rng,0:3)
            reward = rand(rng,(-1.,0.,1.))
            optimistic_update!(model,s,a,reward,y,y==0)
            rewards[a,s] += reward/8
            y==0 || (p[y,a,s] += 1/8)
        end
        exact = value_iteration(FiniteMDP(rewards,p;discount=0.8);tolerance=1e-13)
        result = optimistic_plan!(model)
        @test result.values ≈ exact.values atol=6e-10
        @test result.q ≈ exact.q atol=6e-10
    end
end

@testset "Optimistic exploration learns a delayed reward from scratch" begin
    for (algorithm,beta) in ((:rmax,0.),(:mbie_eb,0.2))
        m = OptimisticModel(3,2;algorithm,discount=0.8,beta)
        calls = Ref(0)
        step = function (s,a)
            calls[] += 1
            a==1 && return (nothing,0.2,true)
            s==3 ? (nothing,1.,true) : (s+1,0.,false)
        end
        stats = train_optimistic!(m,()->1,step;episodes=8,max_steps=3)
        @test stats.returns == [0.2,0.2,0.2,1,1,1,1,1]
        @test stats.lengths == [1,2,3,3,3,3,3,3]
        @test all(stats.terminated)
        plan = optimistic_plan!(m)
        @test plan.policy == [2,2,2]
        @test calls[] == sum(stats.lengths) == 21
        @test sum(m.counts) == (algorithm===:rmax ? 6 : 21)
    end
    m = OptimisticModel(1,1;discount=0.75)
    stats = train_optimistic!(m,()->1,(s,a)->(1,0.5,false);episodes=1,max_steps=1)
    @test !only(stats.terminated)
    @test only(optimistic_plan!(m).values) ≈ 2.
end

@testset "Optimistic model validation and planning budget" begin
    mask = Bool[0 1;1 1]
    m = OptimisticModel(2,2;legal=mask)
    mask .= true
    @test select_action(m,1)==2
    @test optimistic_plan!(m).q[1,1]==-Inf
    for args in ((0,2,0,1,false),(true,2,0,1,false),(1,1,0,1,false),(1,3,0,1,true),
                 (1,2,Inf,1,true),(1,2,NaN,1,false),(1,2,-2,1,false),(1,2,2,1,true),
                 (1,2,0,nothing,false),(1,2,0,3,false),(1,2,0,false,false))
        @test_throws ArgumentError optimistic_update!(m,args...)
    end
    @test_throws ArgumentError optimistic_update!(m,Transition(1,2,1.,1,true;n_steps=2))
    @test all(iszero,m.counts) && all(iszero,m.successors) && all(iszero,m.rewards)
    @test optimistic_plan!(m).reused
    for kwargs in ((;algorithm=:invalid),(;discount=1),(;discount=NaN),(;known_after=0),
                   (;known_after=true),(;algorithm=:mbie_eb,beta=-1),(;algorithm=:mbie_eb,known_after=2),
                   (;beta=1),(;reward_bound=Inf),(;reward_bound=0),(;tolerance=-1),
                   (;discount=big"-1e-400"),(;tolerance=big"-1e-400"),
                   (;algorithm=:mbie_eb,beta=big"-1e-400"),(;beta=big"1e-400"),
                   (;max_iterations=false),(;legal=falses(1,1)))
        @test_throws ArgumentError OptimisticModel(1,1;kwargs...)
    end
    @test_throws ArgumentError OptimisticModel(typemax(Int),1)
    @test_throws DimensionMismatch OptimisticModel(1,1;legal=trues(2,1))
    @test_throws ArgumentError train_optimistic!(m,()->error("reset"),nothing;episodes=1,max_steps=0)
    limited = OptimisticModel(1,1;discount=0.9,max_iterations=1)
    optimistic_update!(limited,1,1,0,1,false)
    @test_throws ErrorException optimistic_plan!(limited)
    @test_throws ErrorException select_action(limited,1)
end
