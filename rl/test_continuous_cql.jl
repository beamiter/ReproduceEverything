using Test, Flux, Random
using Statistics: mean

@testset "CQL density correction, temperature and detached proposals" begin
    q = [0.1 0.5; -0.7 0.3; 0.9 -0.2]
    logged = [0.2,-0.3]
    rho = [0.25 0.1; 0.4 0.5; 0.2 2.]
    t = 0.5
    penalty(y,z,l) = continuous_cql_penalty(y,z,l;temperature=t)
    # Only Q is divided by T. Integrate over actions, not the proposal.
    w = exp.(q ./ t) ./ rho
    expected = mean(t .* log.(vec(mean(w;dims=1))) .- logged)
    @test penalty(logged,q,log.(rho)) ≈ expected
    @test penalty(logged',q,log.(rho)) ≈ expected
    dy, dz, dl = Flux.gradient(penalty,logged,q,log.(rho))
    @test dy ≈ [-0.5,-0.5]
    @test dz ≈ w ./ sum(w;dims=1) ./ 2
    @test dl === nothing
    @test sum(dy) + sum(dz) ≈ 0 atol=1e-12
    @test penalty(logged .+ 1e5,q .+ 1e5,log.(rho)) ≈ expected atol=1e-9
    # The log of the volume of [-1,1]^3 survives even at a large offset.
    @test penalty([1e30],fill(1e30,10,1),fill(-3log(2),10,1)) ≈ t*3log(2)
    @test isfinite(penalty([0.],reshape([1e8,-1e8],2,1),zeros(2,1)))
    wide = continuous_cql_penalty([1e308],reshape([1e308,-1e308],2,1),zeros(2,1);
                                  temperature=1e308)
    @test wide/1e308 ≈ log((1+exp(-2))/2)
    @test_throws DimensionMismatch penalty(logged,q,zeros(2,3))
    @test_throws DimensionMismatch penalty([1.],q,rho)
    @test_throws ArgumentError penalty(logged,q,fill(-Inf,3,2))
    @test_throws ArgumentError penalty(logged,fill(NaN,3,2),rho)
end

function continuous_cql_fixture(;discount=0.75)
    actor = Dense(Float32[0.25 -0.5; 0.3 0.15; -0.6 -0.45; -0.3 -0.4],false)
    c1 = Dense(Float32[0.2 0.8 0.1 0.5],false)
    c2 = Dense(Float32[0.5 0.1 0.6 0.1],false)
    agent = SACAgent(actor,c1,c2;alpha=0.2,discount,tau=0.25,automatic_entropy=true)
    agent.target_critics[1].weight .-= 0.8f0
    data = (Float32[1 0; 0 1], Float32[-1 1; 0.2 0.3], Float32[1,-1],
            Float32[1 NaN; 1 NaN], [false,true])
    return agent,data
end

@testset "CQL mixture sampling and independent joint densities" begin
    agent,data = continuous_cql_fixture()
    x = data[1]
    k = 3
    rng = MersenneTwister(371)
    probe = copy(rng)
    draws = JuliaFunRL._cql_proposals(agent.actor,x,2,k,rng)
    @test draws.states == repeat(x;inner=(1,2k))
    uniform = 2f0 .* rand(probe,Float32,2,2k) .- 1f0
    noise = randn(probe,Float32,2,2k)
    @test rand(rng) == rand(probe)
    for j in 1:2
        params = agent.actor(x[:,j])
        mu, sigma = params[1:2], exp.(params[3:4])
        for i in 1:2k
            idx = (j-1)*k + mod1(i,k)
            a = i <= k ? uniform[:,idx] : tanh.(mu .+ sigma .* noise[:,idx])
            @test draws.actions[:,(j-1)*2k+i] ≈ a
            z = (atanh.(Float64.(a)) .- mu) ./ sigma
            pi_a = prod(exp.(-z.^2 ./ 2) ./ (sqrt(2π) .* sigma .* (1 .- Float64.(a).^2)))
            @test exp(draws.log_densities[i,j]) ≈ (0.25+pi_a)/2 rtol=2e-5
        end
    end
    # A saturated Gaussian still has finite pre-tanh log density.
    agent.actor.weight[1:2,:] .= 100f0
    saturated = JuliaFunRL._cql_proposals(agent.actor,x,2,k,rng)
    @test all(isfinite,saturated.log_densities)
    @test minimum(saturated.log_densities) >= -3log(2)
end

@testset "Continuous CQL soft targets, critic penalties and gradient isolation" begin
    agent,data = continuous_cql_fixture()
    x,a,r,nx,done = data
    initial = deepcopy(agent)
    replica = deepcopy(agent)
    rng = MersenneTwister(172)
    probe = copy(rng)
    active = nx[:,1:1]
    alpha = sac_temperature(agent)
    sample = sac_sample(agent.actor(active),randn(probe,Float32,2,1))
    input = vcat(active,sample.actions)
    qnext = minimum(only(c(input)) for c in agent.target_critics)
    y = Float32[r[1]+0.75*(qnext-alpha*only(sample.logprobs)),r[2]]
    proposals = JuliaFunRL._cql_proposals(agent.actor,x,2,4,probe)
    actor_draw = sac_sample(agent.actor(x),randn(probe,Float32,2,2))
    stats = continuous_cql_update!(agent,data...;samples=4,temperature=0.5,weight=3,rng)
    @test stats.targets ≈ y
    @test rand(rng) == rand(probe)
    @test stats.entropy ≈ -mean(actor_draw.logprobs)
    @test stats.alpha == sac_temperature(agent) != alpha
    @test Flux.trainables(agent.actor) != Flux.trainables(initial.actor)
    for (i,c) in enumerate(initial.critics)
        recorded = vec(c(vcat(x,a)))
        q = reshape(c(vcat(proposals.states,proposals.actions)),8,2)
        integral = mean(exp.(Float64.(q) ./ 0.5) ./ exp.(proposals.log_densities);dims=1)
        penalty = mean(0.5 .* log.(vec(integral)) .- recorded)
        td = mean(abs2,recorded .- y)
        @test penalty ≈ (stats.penalty1,stats.penalty2)[i] atol=1e-6
        @test td ≈ (stats.td1_loss,stats.td2_loss)[i] atol=1e-6
        @test td + 3penalty ≈ (stats.critic1_loss,stats.critic2_loss)[i] atol=1e-6
        @test agent.critics[i].weight != c.weight
        @test agent.target_critics[i].weight ≈
            0.75 .* initial.target_critics[i].weight .+ 0.25 .* agent.critics[i].weight
    end
    # Changing only the conservative objective cannot affect this actor step.
    weak = continuous_cql_update!(replica,data...;samples=4,temperature=0.5,weight=0.1,
                                  rng=MersenneTwister(172))
    @test weak.penalty1 == stats.penalty1 && weak.penalty2 == stats.penalty2
    @test weak.critic1_loss != stats.critic1_loss
    @test weak.actor_loss == stats.actor_loss && weak.alpha == stats.alpha
    @test agent.actor_opt == replica.actor_opt
    @test agent.actor.weight == replica.actor.weight
end

@testset "Zero CQL weight replays SAC and validation precedes training" begin
    agent,data = continuous_cql_fixture(;discount=0)
    data[4] .= NaN32
    saved = deepcopy(agent)
    rng = MersenneTwister(171)
    replay = copy(rng)
    for options in ((;weight=-1),(;weight=Inf),(;weight=true),(;temperature=0),
                    (;temperature=NaN),(;samples=0),(;samples=true))
        @test_throws ArgumentError continuous_cql_update!(agent,data...;rng,options...)
    end
    @test_throws ArgumentError continuous_cql_update!(agent,data[1],2data[2],data[3:end]...;rng)
    @test Flux.trainables(agent.critics) == Flux.trainables(saved.critics)
    stats = continuous_cql_update!(agent,data...;weight=0,rng)
    plain = sac_update!(saved,data...;rng=replay)
    @test all(stats[key] == plain[key] for key in keys(plain))
    @test stats.penalty1 == stats.penalty2 == 0
    @test rand(rng) == rand(replay)
    @test Flux.trainables(agent.critics) == Flux.trainables(saved.critics)
    @test agent.actor.weight == saved.actor.weight
    @test continuous_cql_update!(agent,data...;rng,samples=1).targets == data[3]
end
