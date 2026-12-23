@testset "Double Q selects and evaluates with different tables" begin
    agent = DoubleQAgent(Int; n_actions=3,discount=0.5,learning_rate=1,
                         rng=MersenneTwister(88))
    q_values!(agent.first,2) .= [10,1,-5]
    q_values!(agent.second,2) .= [-2,5,1]
    @test double_q_values(agent,2) == [4,3,-2]
    @test select_action(agent,2;explore=false) == 1
    @test double_q_values(agent,4) == zeros(3)
    @test !haskey(agent.first.q,4) && !haskey(agent.second.q,4)
    seen = Set{Int}()
    for s in 10:25
        stats = double_q_update!(agent,s,1,1,2,false)
        # First table selects action 1 and reads -2. Second selects 2 and reads 1.
        expected = stats.table==1 ? 0.0 : 1.5
        @test stats.td_error == expected
        @test double_q_values(agent,s)[1] == expected/2
        @test haskey(agent.first.q,s) != haskey(agent.second.q,s)
        push!(seen,stats.table)
    end
    @test seen == Set([1,2])
    @test double_q_update!(agent,5,2,7,nothing,true).td_error == 7
    @test double_q_values(agent,5) == [0,3.5,0]
    saved = copy(agent.first.rng)
    @test_throws ArgumentError double_q_update!(agent,8,1,NaN,2,false)
    @test_throws ArgumentError double_q_update!(agent,8,1,1,nothing,false)
    @test_throws ArgumentError double_q_update!(agent,8,true,1,nothing,true)
    @test_throws BoundsError double_q_update!(agent,8,4,1,nothing,true)
    @test !haskey(agent.first.q,8) && !haskey(agent.second.q,8)
    @test rand(agent.first.rng) == rand(saved)
    copyagent = deepcopy(agent)
    @test double_q_update!(agent,1,2,1,7,false) == double_q_update!(copyagent,1,2,1,7,false)
    a = DoubleQAgent(Int;n_actions=1,discount=0,learning_rate=1)
    @test double_q_update!(a,1,1,2,nothing,false).td_error == 2
    q_values!(a.first,2)[1] = q_values!(a.second,2)[1] = floatmax(Float32)
    @test only(double_q_values(a,2)) == floatmax(Float32)
end
