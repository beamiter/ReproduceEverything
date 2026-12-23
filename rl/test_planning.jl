@testset "Expected SARSA uses the epsilon-greedy distribution" begin
    for eps in (0.0, 0.25, 1.0)
        a = TabularAgent(Int; learning_rate=0.5, discount=0.5, epsilon=eps,
                         n_actions=3, rng=MersenneTwister(123))
        q_values!(a,1) .= [2,2,-4]
        ref = copy(a.rng)
        err = expected_sarsa_update!(a,1,1,1,1,false)
        @test err ≈ -eps
        @test a.q[1][1] ≈ 2 - eps/2
        @test rand(a.rng) == rand(ref)
        @test expected_sarsa_update!(a,2,1,3,nothing,true) == 3
        @test a.q[2][1] == 1.5
        @test_throws ArgumentError expected_sarsa_update!(a,3,1,NaN,4,false)
        @test !haskey(a.q,3) && !haskey(a.q,4)
    end
    huge = TabularAgent(Int; learning_rate=1, discount=1, epsilon=1, n_actions=3)
    q_values!(huge,2) .= floatmax(Float32)
    expected_sarsa_update!(huge,1,1,0,2,false)
    @test huge.q[1][1] == floatmax(Float32)
end

@testset "Dyna-Q learns and revises the deterministic model" begin
    a = TabularAgent(Int; learning_rate=1, discount=0.5, n_actions=2, rng=MersenneTwister(984))
    m = DynaQModel(a)
    ref = copy(a.rng)
    @test dyna_q_update!(a,m,1,1,0,2,false;planning_steps=0) ==
          (td_error=0., planning_steps=0, model_size=1)
    @test rand(a.rng) == rand(ref)
    @test a.q[1][1] == 0
    # Planning propagates the new reward without a second real visit to state 1.
    result = dyna_q_update!(a,m,2,2,4,nothing,true;planning_steps=50)
    @test result.td_error == 4 && result.model_size == 2
    @test a.q[1][1] == 2
    @test a.q[2][2] == 4
    dyna_q_update!(a,m,2,2,1,nothing,true;planning_steps=50)
    @test length(m) == 2
    @test a.q[1][1] == 0.5
    dyna_q_update!(a,m,1,1,-1,nothing,true)
    @test a.q[1][1] == -1
    @test m.outcomes[(1,1)] == (-1f0,nothing,true)
    saved = deepcopy(a.q)
    @test_throws ArgumentError dyna_q_update!(a,m,3,1,1,4,false;planning_steps=-1)
    @test_throws ArgumentError dyna_q_update!(a,m,3,1,1,4,false;planning_steps=true)
    @test_throws ArgumentError dyna_q_update!(a,m,3,1,1,nothing,false)
    @test_throws BoundsError dyna_q_update!(a,m,3,3,1,4,false)
    @test_throws ArgumentError dyna_q_update!(a,m,3,1,NaN,4,false)
    @test_throws DimensionMismatch dyna_q_update!(a,DynaQModel(TabularAgent(Int)),3,1,1,4,false)
    @test a.q == saved && length(m) == 2
end
