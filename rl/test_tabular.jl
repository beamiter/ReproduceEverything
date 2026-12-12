@testset "Tabular updates validate before mutation" begin
    for sarsa in (false,true)
        update(agent,state,action,reward,next,terminal) = sarsa ?
            sarsa_update!(agent,state,action,reward,next,2,terminal) :
            q_learning_update!(agent,state,action,reward,next,terminal)
        agent = TabularAgent(Int; n_actions=2,learning_rate=0.5,discount=1)
        m = floatmax(Float32)
        q_values!(agent,1)[1] = -m
        delta = update(agent,1,1,m,nothing,true)
        @test delta == 2Float64(m)
        @test agent.q[1][1] == 0
        @test !haskey(agent.q,2)
        agent.learning_rate=1f0
        q_values!(agent,1)[1]=m
        update(agent,1,1,1.,nothing,true)
        @test agent.q[1][1]==1
        q_values!(agent,2)[2]=m
        saved=deepcopy(agent.q)
        @test_throws ArgumentError update(agent,3,1,m,2,false)
        @test agent.q==saved
        for r in (NaN,Inf,1e100)
            @test_throws ArgumentError update(agent,3,1,r,4,false)
            @test agent.q==saved
        end
        @test_throws BoundsError update(agent,3,3,1.,4,false)
        @test_throws ArgumentError update(agent,3,true,1.,4,false)
        @test agent.q==saved
        agent.discount = 0
        @test update(agent,3,1,4.,nothing,false)==4
        @test agent.q[3][1]==4
    end
    agent=TabularAgent(Int;n_actions=2)
    @test_throws BoundsError sarsa_update!(agent,1,1,0.,2,3,false)
    @test_throws ArgumentError sarsa_update!(agent,1,1,0.,2,true,false)
    @test isempty(agent.q)
    @test_throws ArgumentError TabularAgent(Int;n_actions=true)
    @test_throws ArgumentError Transition(1,1,0.,2,false;n_steps=true)
    @test_throws ArgumentError Transition(1,true,0.,2,false)
    for n in (0,-1,1.5,1.,true)
        @test_throws ArgumentError c51_projection(fill(.5,2,1),[0.],[false],[-1.,1.];n_steps=[n])
    end
end

@testset "Large GridWorld bounds" begin
    high=typemax(Int)
    env=GridWorld(size=(high,high),start=(high,high),goal=(1,1),trap=nothing)
    @test step!(env,2)==((high,high),-0.1f0,false)
    @test step!(env,4)==((high,high),-0.1f0,false)
    @test step!(env,1)==((high-1,high),-0.1f0,false)
    @test step!(env,3)==((high-1,high-1),-0.1f0,false)
    @test_throws ArgumentError step!(env,true)
    @test_throws BoundsError step!(env,5)
    @test env.position == (high-1,high-1)
end

@testset "DQN refuses invalid gradients before updating Adam" begin
    model = Flux.Dense(zeros(Float32,2,2),zeros(Float32,2),sqrt)
    target = deepcopy(model)
    batch = [Transition(Float32[1,2],1,1.,Float32[2,1],true)]
    optimizer = Flux.setup(Flux.Adam(),model)
    saved = deepcopy(optimizer)
    @test_throws ErrorException dqn_update!(model,target,optimizer,batch)
    @test Flux.trainables(model)==Flux.trainables(target)
    @test optimizer==saved
end

@testset "DQN retains one column per example and omits unused successors" begin
    function fit(batch;discount=0.5f0,double_q=true)
        model = Flux.Dense(zeros(Float32,2,2),false)
        optimizer = Flux.setup(Flux.Descent(0.1f0),model)
        seen = Matrix{Float32}[]
        function target(next)
            @assert all(isfinite,next)
            push!(seen,copy(next))
            return 2f0 .* next
        end
        loss, errors = dqn_update!(model,target,optimizer,batch;
            config=DQNConfig(;discount,double_q,huber_delta=10))
        return loss,errors,model.weight,seen
    end
    terminal = Transition(Float32[1,0],1,1.,Float32[],true)
    regular = Transition(Float32[0,1],2,1.,Float32[2,3],false)
    loss,errors,weight,seen = fit([terminal])
    @test loss == 0.5
    @test errors ≈ [-0.9]
    @test weight ≈ Float32[0.1 0;0 0]
    @test isempty(seen)
    for double_q in (false,true)
        # Double Q uses the online model's tied first action. The ordinary
        # target maximizes over the second action instead.
        q = double_q ? 3. : 4.
        loss,errors,weight,seen = fit([regular];double_q)
        @test loss == 0.5q^2
        @test errors ≈ [-0.9q] atol=2e-7
        @test weight[2,2] ≈ 0.1q
        @test seen == [reshape(Float32[2,3],2,1)]
        loss,errors,weight,seen = fit([terminal regular];double_q)
        @test loss == (1+q^2)/4
        @test errors ≈ [-0.95,-0.95q] atol=2e-7
        @test weight ≈ [0.05 0;0 0.05q]
        @test seen == [reshape(Float32[2,3],2,1)]
    end
    bad = Transition(Float32[0,1],2,1.,Float32[Inf,NaN],false)
    loss,errors,weight,seen = fit([bad];discount=0.)
    @test isempty(seen) && loss==0.5
    matrix = Transition(Float32[1 0],1,1.,Float32[2 3],false)
    @test fit([matrix])[4]==[reshape(Float32[2,3],2,1)]
    @test_throws DimensionMismatch fit([Transition(Float32[0,1],2,1.,Float32[2],false)])
    @test_throws ArgumentError fit([Transition(Float32[],2,1.,Float32[],true)])
end
