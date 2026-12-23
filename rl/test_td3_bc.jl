@testset "TD3+BC detached critic scaling" begin
    policy = Float32[0.1 -0.3; 0.2 0.4]
    logged = Float32[-0.1 0.2; 0.3 -0.1]
    q = Float32[-1,3]
    stats = td3_bc_loss(policy,logged,q;alpha=3)
    @test stats.q_weight == 1.5
    @test stats.behavior_loss ≈ sum(abs2,policy-logged)/4 rtol=1e-6
    @test stats.loss ≈ stats.behavior_loss - 1.5
    gp,gq = Flux.gradient((p,v) -> td3_bc_loss(p,logged,v;alpha=3).loss,policy,q)
    @test gp ≈ (policy-logged)/2
    @test gq ≈ Float32[-0.75,-0.75]
    @test td3_bc_loss(policy,logged,[0 0];alpha=1,epsilon=0.5).q_weight == 2
    @test td3_bc_loss(policy,logged,q;alpha=0).loss == stats.behavior_loss
    @test td3_bc_loss(logged,logged,fill(floatmax(Float64),2)).loss ≈ -2.5
    @test td3_bc_loss(zeros(1,3),zeros(1,3),fill(floatmax(Float64)/3,3)).loss ≈ -2.5
    @test_throws DimensionMismatch td3_bc_loss(policy,logged[:,1:1],q)
    @test_throws DimensionMismatch td3_bc_loss(policy,logged,[1])
    @test_throws ArgumentError td3_bc_loss(policy,logged,[1,Inf])
    @test_throws ArgumentError td3_bc_loss(policy,10logged,q)
end

@testset "Offline TD3 changes only delayed actor objective" begin
    agent = TD3Agent(Flux.Dense(zeros(Float32,1,1),false),
        Flux.Dense(Float32[0 1],Float32[1]),Flux.Dense(Float32[0 2],Float32[2]);tau=1)
    baseline = deepcopy(agent)
    data = (ones(Float32,1,2),fill(-0.5f0,1,2),Float32[0.5,0.5],fill(NaN32,1,2),trues(2))
    for kw in ((;alpha=-1),(;alpha=NaN),(;alpha=true),(;epsilon=0))
        @test_throws ArgumentError td3_bc_update!(agent,data...;kw...)
    end
    @test agent.updates == 0
    @test td3_bc_update!(agent,data...;alpha=0.25) == td3_update!(baseline,data...)
    stats = td3_bc_update!(agent,data...;alpha=0.25)
    @test stats.actor_loss == 0
    @test td3_update!(baseline,data...).actor_loss == -1
    @test agent.actor.weight[1] < 0 < baseline.actor.weight[1]
    @test agent.target_actor.weight == agent.actor.weight
    @test Flux.trainables(agent.critics) == Flux.trainables(baseline.critics)
end
