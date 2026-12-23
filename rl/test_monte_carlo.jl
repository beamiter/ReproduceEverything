@testset "First and every visit MC control" begin
    loop = Transition(1,1,0,1,false)
    finish = Transition(1,1,1,2,true)
    episode = [loop,loop,finish]
    first = MonteCarloControl(Int;discount=0.5,n_actions=2)
    every = MonteCarloControl(Int;discount=0.5,n_actions=2,method=:every_visit)
    @test mc_update!(first,episode) == 1
    @test mc_update!(every,episode) == 3
    @test first.q[1][1] == 0.25
    @test every.q[1][1] ≈ (0.25+0.5+1)/3
    @test exp(every.log_weights[1][1]) ≈ 3
    @test mc_update!(first,[loop,Transition(1,2,2,2,true)]) == 2
    @test first.q[1] ≈ [0.625,2]
    @test select_action(first,1;explore=false) == 2
    @test select_action(first,3;explore=false) == 1
    @test !haskey(first.q,3)
    @test_throws ArgumentError MonteCarloControl(Int;method=:invalid)
    @test_throws ArgumentError weighted_mc_update!(first,episode,ones(3))
    for invalid in ([],[loop],[finish,finish],[loop,Transition(2,1,1,2,true)],
                    [Transition(1,3,1,2,true)],[Transition(1,1,1,2,true;n_steps=2)])
        @test_throws ArgumentError mc_update!(first,invalid)
    end
    @test first.q[1] ≈ [0.625,2]
end

@testset "Weighted importance sampling control" begin
    m = MonteCarloControl(Int;n_actions=2,discount=1,method=:weighted)
    start = Transition(1,1,0,2,false)
    finish(a,r) = Transition(2,a,r,3,true)
    @test weighted_mc_update!(m,[start,finish(2,2)],[0.1,0.25]) == 2
    @test weighted_mc_update!(m,[start,finish(1,0)],[0.5,0.25]) == 1
    @test weighted_mc_update!(m,[start,finish(2,5)],[0.8,0.5]) == 2
    @test m.q[1][1] ≈ (4*2+2*5)/6
    @test m.q[2] ≈ [0,3.5]
    @test exp(m.log_weights[1][1]) ≈ 6
    @test_throws ArgumentError mc_update!(m,[start,finish(1,1)])
    @test_throws DimensionMismatch weighted_mc_update!(m,[start,finish(2,1)],[1.])
    for invalid in (0,-1,Inf,NaN,1.5)
        @test_throws ArgumentError weighted_mc_update!(m,[start,finish(2,1)],[invalid,1.])
    end
    @test m.q[2] ≈ [0,3.5]

    # Ordinary products would exceed floatmax long before the first state.
    long = MonteCarloControl(Int;n_actions=1,discount=1,method=:weighted)
    for r in (1,3)
        episode = [Transition(i,1,i==1100 ? r : 0,i+1,i==1100) for i in 1:1100]
        @test weighted_mc_update!(long,episode,fill(0.5,1100)) == 1100
    end
    @test long.q[1][1] ≈ 2 atol=1e-10
    @test long.log_weights[1][1] ≈ 1100*log(2)
    rare = MonteCarloControl(Int;n_actions=1,discount=1,method=:weighted)
    weighted_mc_update!(rare,[Transition(1,1,1f30,2,true)],[1.])
    weighted_mc_update!(rare,[start,finish(1,0)],[1.,1e-20])
    @test rare.q[1][1] ≈ Float64(1f30)/1e20
end
