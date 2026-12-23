@testset "Prioritized sweeping propagates only modeled dependencies" begin
    agent = TabularAgent(Int;n_actions=2,discount=0.5,learning_rate=1)
    m = SweepingModel(agent)
    observe(s,a,r,next,done) = prioritized_sweeping_update!(m,s,a,r,next,done;planning_steps=0)
    @test sweep!(m,0) == sweep!(m,10) == 0
    @test observe(1,1,0,2,false) == (;td_error=0.,planning_steps=0,model_size=1)
    observe(2,1,0,3,false)
    observe(3,1,4,nothing,true)
    observe(4,2,-1,nothing,true)
    @test isempty(agent.q) && length(m)==4
    @test sweep!(m,1) == 1
    @test agent.q[3][1]==4 && !haskey(agent.q,4)
    @test m.priorities == [0,2,0,1]
    @test sweep!(m,2)==2
    @test agent.q[2][1]==2 && agent.q[1][1]==1 && !haskey(agent.q,4)
    @test sweep!(m,20)==1 && agent.q[4][2]==-1
    @test iszero(m.priorities)
    # Redirect 1→2 to 1→3, then delete the edge with a terminal observation.
    observe(1,1,0,3,false)
    @test !haskey(m.predecessors,2) && m.predecessors[3]==Set([1,2])
    @test sweep!(m,10)==1 && agent.q[1][1]==2
    observe(1,1,8,nothing,true)
    @test m.predecessors[3]==Set([2]) && length(m)==4
    observe(1,1,2,nothing,true)
    @test sweep!(m,2)==0
    @test prioritized_sweeping_update!(m,3,1,0,nothing,true).planning_steps == 2
    @test agent.q[2][1] == 0 && agent.q[1][1] == 2
end

@testset "Sweeping budget, thresholds, partial steps and loops" begin
    a = TabularAgent(Int;n_actions=1,discount=0.5,learning_rate=0.5)
    m = SweepingModel(a;threshold=0.125)
    @test prioritized_sweeping_update!(m,1,1,1,nothing,true;planning_steps=50).planning_steps==3
    @test a.q[1][1]==0.875
    loop = SweepingModel(TabularAgent(Int;n_actions=1,discount=0.5,learning_rate=1);threshold=0)
    prioritized_sweeping_update!(loop,1,1,1,1,false;planning_steps=2)
    @test loop.agent.q[1][1]==1.5
    @test 0 < sweep!(loop,100) < 100
    @test loop.agent.q[1][1]==2 && sweep!(loop,1)==0
    @test_throws ArgumentError SweepingModel(a;threshold=Inf)
    @test_throws ArgumentError sweep!(m,-1)
    @test_throws ArgumentError prioritized_sweeping_update!(m,2,1,2,nothing,true;planning_steps=true)
    @test_throws ArgumentError prioritized_sweeping_update!(m,2,1,2,nothing,false)
    @test_throws ArgumentError prioritized_sweeping_update!(m,2,true,1,1,false)
    @test_throws ArgumentError prioritized_sweeping_update!(m,2,1,Inf,1,false)
    @test_throws BoundsError prioritized_sweeping_update!(m,2,2,1,1,false)
    @test length(m)==1 && length(a.q)==1
end

@testset "Sweeping rejects overflow before committing an edge or backup" begin
    huge = floatmax(Float32)
    m = SweepingModel(TabularAgent(Int;n_actions=1,learning_rate=1,discount=1))
    prioritized_sweeping_update!(m,2,1,huge,nothing,true)
    @test_throws ArgumentError prioritized_sweeping_update!(m,1,1,huge,2,false)
    @test length(m)==1 && sweep!(m,1)==0 && isempty(m.predecessors)
    # The second case would overflow a predecessor only after updating s=2.
    n = SweepingModel(TabularAgent(Int;n_actions=1,learning_rate=1,discount=1))
    prioritized_sweeping_update!(n,1,1,huge,2,false)
    prioritized_sweeping_update!(n,2,1,huge,nothing,true;planning_steps=0)
    before = deepcopy(n.agent.q),copy(n.priorities)
    @test_throws ArgumentError sweep!(n,1)
    @test (n.agent.q,n.priorities)==before
    prioritized_sweeping_update!(n,1,1,0,nothing,true;planning_steps=0)
    @test sweep!(n,2)==2 && n.agent.q[2][1]==huge
end
