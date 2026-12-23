@testset "Accumulating traces, delay and episode boundaries" begin
    for step in (sarsa_lambda_update!,watkins_q_lambda_update!)
        agent = TabularAgent(Int;n_actions=2,learning_rate=1,discount=0.5)
        c = TraceControl(agent;lambda=0.75)
        @test step(c,1,1,0,2,1,false) == 0
        @test c.traces[(1,1)] == 0.375
        @test step(c,2,1,0,3,2,false) == 0
        @test step(c,3,2,4,nothing,nothing,true) == 4
        @test [agent.q[1][1],agent.q[2][1],agent.q[3][2]] == [0.5625,1.5,4]
        @test isempty(c.traces)
        # A time limit bootstraps at the final observation, then cuts credit.
        @test step(c,4,1,1,3,2,false;truncated=true) == 3
        @test isempty(c.traces) && agent.q[4][1] == 3
        @test step(c,5,2,-3,nothing,nothing,true) == -3
        @test agent.q[4][1] == 3
        # Accumulation counts repeat visits to the same pair, even at a tie.
        step(c,6,1,0,6,1,false)
        step(c,6,1,2,nothing,nothing,true)
        @test agent.q[6][1] == 2.75
        step(c,7,2,0,2,1,false)
        copyq = deepcopy(agent.q)
        @test reset!(c) === c && isempty(c.traces) && agent.q == copyq
    end
end

@testset "Watkins cuts credit on non-greedy behavior, keeping greedy ties" begin
    agent = TabularAgent(Int;n_actions=2,learning_rate=1,discount=0.5)
    q_values!(agent,2) .= [4,-2]
    a = TraceControl(deepcopy(agent); lambda=1)
    b = TraceControl(deepcopy(agent); lambda=1)
    @test sarsa_lambda_update!(a,1,1,0,2,2,false) == -1
    @test watkins_q_lambda_update!(b,1,1,0,2,2,false) == 2
    @test !isempty(a.traces) && isempty(b.traces)
    sarsa_lambda_update!(a,2,2,6,nothing,nothing,true)
    watkins_q_lambda_update!(b,2,2,6,nothing,nothing,true)
    @test a.agent.q[1][1] == 3 && b.agent.q[1][1] == 2
    # The current action becomes better than action 2 on this self-loop.
    # At decision time both actions were maximizing.
    watkins_q_lambda_update!(b,3,1,1,3,2,false)
    @test b.traces[(3,1)] == 0.5
    watkins_q_lambda_update!(b,3,2,0,3,2,false)
    @test isempty(b.traces)
    @test b.agent.q[3] == [1.25,0.5]
    c = TraceControl(agent;lambda=0)
    @test watkins_q_lambda_update!(c,1,2,0,2,nothing,false) == 2
    @test isempty(c.traces)
end

@testset "Trace validation before changing the trajectory" begin
    agent = TabularAgent(Int;n_actions=2,learning_rate=1,discount=1)
    for x in (true,NaN,-1,1.1)
        @test_throws ArgumentError TraceControl(agent;lambda=x)
    end
    c = TraceControl(agent;lambda=1)
    for _ in 1:2
        sarsa_lambda_update!(c,1,1,0,1,1,false)
    end
    before = deepcopy(agent.q),copy(c.traces)
    @test_throws ArgumentError sarsa_lambda_update!(c,2,1,floatmax(Float32),nothing,nothing,true)
    @test_throws ArgumentError sarsa_lambda_update!(c,2,1,0,1,nothing,false)
    @test_throws ArgumentError watkins_q_lambda_update!(c,2,1,0,"2",1,false)
    @test_throws BoundsError watkins_q_lambda_update!(c,2,1,0,3,3,false)
    @test_throws ArgumentError sarsa_lambda_update!(c,1,true,0,2,1,false)
    @test_throws ArgumentError watkins_q_lambda_update!(c,1,1,NaN,nothing,nothing,true)
    @test (agent.q,c.traces) == before
end

@testset "Zero lambda retains the one-step target despite cancellation" begin
    for step in (sarsa_lambda_update!,watkins_q_lambda_update!)
        agent = TabularAgent(Int;n_actions=1,learning_rate=1)
        q_values!(agent,1)[1] = floatmax(Float32)
        control = TraceControl(agent;lambda=0)
        step(control,1,1,1,nothing,nothing,true)
        @test agent.q[1][1] == 1 && isempty(control.traces)
    end
end
