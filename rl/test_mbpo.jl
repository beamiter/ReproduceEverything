function mbpo_fixture()
    actor = Dense(zeros(Float32,2,1),false)
    q1 = Dense(Float32[0.5 1],false)
    q2 = Dense(Float32[0.1 -0.25],false)
    agent = SACAgent(actor,q1,q2;discount=0.6)
    x = Float32[-1 1 -0.5 0.5]
    data = (;states=x,actions=Float32[-0.4 0.6 0 0.1],rewards=fill(2f0,4),
            next_states=x .+ 0.5f0,terminated=Bool[0,1,0,1])
    return agent,data
end

@testset "MBPO Gaussian likelihood and independent bootstraps" begin
    parameters = reshape([3.,0.,log(2.),0.],4,1)
    y = reshape([1.,-2.],2,1)
    # Standardized residuals 1 and 2, standard deviations 2 and 1.
    @test mbpo_nll(parameters,y) ≈ 2.5 + log(4π)
    g = only(Flux.gradient(p -> mbpo_nll(p,y),parameters))
    @test vec(g) ≈ [0.5,2,0,-3]
    clipped = reshape([1.,-2.,20.,-20.],4,1)
    @test mbpo_nll(clipped,y) ≈ log(2π)-4
    @test_throws DimensionMismatch mbpo_nll(parameters[1:3,:],y)
    @test_throws ArgumentError mbpo_nll(parameters,y;max_log_std=-6)
    @test_throws ArgumentError mbpo_nll(parameters,y .* NaN)

    _,real = mbpo_fixture()
    model() = Dense(zeros(Float32,4,2),zeros(Float32,4))
    m = model()
    @test_throws ArgumentError MBPOEnsemble((m,m))
    @test_throws ArgumentError MBPOEnsemble((m,))
    ensemble = MBPOEnsemble((m,model());learning_rate=0.01)
    rng = MersenneTwister(721)
    check = copy(rng)
    result = mbpo_fit!(ensemble,real;epochs=5,rng)
    @test result.indices == (rand(check,1:4,4),rand(check,1:4,4))
    @test rand(check) == rand(rng)
    @test result.initial ≈ fill(log(2π)+0.5*(0.25+4),2)
    @test all(result.losses .< result.initial)
    @test all(net -> all(!iszero,net.bias),ensemble.models)
    saved = copy.(Flux.trainables(ensemble.models))
    # Unlike a TD target, the dynamics model requires a terminal observation.
    real.next_states[1,2] = NaN32
    @test_throws ArgumentError mbpo_fit!(ensemble,real)
    @test_throws ArgumentError mbpo_fit!(ensemble,real;epochs=false)
    @test saved == Flux.trainables(ensemble.models)
end

@testset "MBPO stochastic branches stop independently" begin
    agent,real = mbpo_fixture()
    predictor(i) = Dense(zeros(Float32,4,2),Float32[1,2i,0,0])
    ensemble = MBPOEnsemble((predictor(1),predictor(2)))
    rng = MersenneTwister(721)
    check = copy(rng)
    terminal(s,a,y) = only(s) > 0
    simulation = mbpo_rollout(ensemble,agent,real;starts=16,horizon=2,terminate=terminal,rng)
    roots = rand(check,1:4,16)
    x = real.states[:,roots]
    live = collect(1:16)
    @test roots == simulation.roots
    for step in 1:2
        n = length(live)
        @test step==1 || 0 < n < 16
        columns = findall(==(step),simulation.steps)
        @test simulation.branches[columns] == live
        @test simulation.states[:,columns] == x
        expected_actions = tanh.(randn(check,Float32,1,n))
        ids = rand(check,1:2,n)
        noise = randn(check,Float32,2,n)
        y = x .+ (1f0 .+ noise[1:1,:])
        @test simulation.actions[:,columns] ≈ expected_actions
        @test simulation.members[columns] == ids
        @test simulation.next_states[:,columns] ≈ y
        @test simulation.rewards[columns] ≈ 2 .* ids .+ noise[2,:]
        done = vec(x .> 0)
        @test simulation.terminated[columns] == done
        live,x = live[.!done],y[:,.!done]
    end
    @test rand(check) == rand(rng)
    stopped = mbpo_rollout(ensemble,agent,real;starts=3,horizon=4,terminate=(s,a,y)->true,rng)
    @test stopped.steps == ones(Int,3) && all(stopped.terminated)
    open = mbpo_rollout(ensemble,agent,real;starts=3,horizon=4,rng)
    @test length(open.rewards)==12 && !any(open.terminated)
    @test_throws ArgumentError mbpo_rollout(ensemble,agent,real;horizon=0)
    @test_throws ArgumentError mbpo_rollout(ensemble,agent,real;terminate=(s,a,y)->1)
    broken = MBPOEnsemble((Dense(2=>3),Dense(2=>3)))
    @test_throws DimensionMismatch mbpo_rollout(broken,agent,real;starts=2,rng)
end

@testset "Mixed real and model replay is a reproducible SAC update" begin
    agent,real = mbpo_fixture()
    reference = deepcopy(agent)
    synthetic = (;real...,states=real.states .+ 1f0,rewards=fill(-5f0,4))
    real.next_states[1,2] = NaN32
    rng = MersenneTwister(904)
    check = copy(rng)
    metrics = mbpo_update!(agent,real,synthetic;real_count=3,model_count=5,rng)
    i,j = rand(check,1:4,3),rand(check,1:4,5)
    @test metrics.real_indices == i && metrics.model_indices == j
    expected = sac_update!(reference,hcat(real.states[:,i],synthetic.states[:,j]),
                           real.actions[:,vcat(i,j)],vcat(real.rewards[i],synthetic.rewards[j]),
                           real.next_states[:,vcat(i,j)],real.terminated[vcat(i,j)];rng=check)
    @test metrics.targets == expected.targets
    @test metrics.actor_loss == expected.actor_loss
    @test rand(rng) == rand(check)
    @test !all(iszero,agent.actor.weight)
    for field in (:actor,:critics,:target_critics)
        @test Flux.trainables(getproperty(agent,field)) == Flux.trainables(getproperty(reference,field))
    end
    @test_throws ArgumentError mbpo_update!(agent,real,synthetic;model_count=0)
    @test_throws ArgumentError mbpo_update!(agent,real,(;synthetic...,actions=fill(2f0,1,4)))
    @test_throws DimensionMismatch mbpo_update!(agent,real,(;synthetic...,actions=zeros(Float32,2,4)))
    @test_throws DimensionMismatch mbpo_update!(agent,real,(;synthetic...,rewards=zeros(2,2)))
end
