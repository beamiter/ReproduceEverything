using Test, Flux, Random
using Statistics: mean

@testset "Logged tanh actions and exact density derivatives" begin
    a = Float64[0.25 -0.75; -0.5 0.1]
    p = Float64[0.3 0.1; 0.25 -0.1; -0.3 0.7; -0.4 -0.2]
    sigma = exp.(p[3:4,:])
    z = (atanh.(a) .- p[1:2,:]) ./ sigma
    terms = -0.5 .* (log(2π) .+ z.^2) .- log.(sigma) .- log.(1 .- a.^2)
    @test continuous_offline_logprobs(p,a) ≈ vec(sum(terms;dims=1))
    gradient = only(Flux.gradient(x -> sum(continuous_offline_logprobs(x,a)),p))
    @test gradient ≈ vcat(z ./ sigma,z.^2 .- 1)
    edge = Float32[1 -1]
    params = Float32[0.1 0.2; -30 5]
    density = continuous_offline_logprobs(params,edge)
    @test all(isfinite,density)
    @test density == continuous_offline_logprobs(Float32[0.1 0.2; -20 2],edge .* prevfloat(1f0))
    @test_throws ArgumentError continuous_offline_logprobs(params,[0 Inf])
    @test_throws ArgumentError continuous_offline_logprobs(params,[-1.1 0])
    @test_throws DimensionMismatch continuous_offline_logprobs(params,a)

    models = (actor=Dense(params,false),)
    states = Float32[1 0; 0 1]
    rng = MersenneTwister(103)
    saved = copy(rng)
    @test continuous_offline_action(models,states;rng) ≈ tanh.(params[1:1,:])
    sample = continuous_offline_action(models,states;rng,deterministic=false)
    @test sample == continuous_offline_action(models,states;rng=saved,deterministic=false)
    @test all(x -> -1 <= x <= 1,sample)
end

@testset "Continuous IQL and AWAC detached likelihood regression" begin
    p = zeros(2,1)
    a = fill(tanh(0.5),1,1)
    nll = 0.5*(log(2π)+0.25) + log(1-only(a)^2)
    for iql in (true,false)
        function objective(q1,q2,v,p,y,lower)
            if iql
                return continuous_iql_loss(q1,q2,v,p,a,y,lower;beta=1,expectile=0.75)
            end
            return continuous_awac_loss(q1,q2,p,a,y,v;lambda=1)
        end
        args = ([2.],[3.],[1.],p,[1.],[2.])
        out = objective(args...)
        @test out.q_loss ≈ 2.5
        @test out.actor_loss ≈ exp(1)*nll
        @test out.loss ≈ 2.5 + out.actor_loss + (iql ? 0.75 : 0)
        grads = Flux.gradient((args...) -> objective(args...).loss, args...)
        @test grads[1] ≈ [1.]
        @test grads[2] ≈ [2.]
        @test iql ? (grads[3] ≈ [-1.5]) : isnothing(grads[3])
        @test vec(grads[4]) ≈ exp(1) .* [-0.5,0.75]
        @test isnothing(grads[5]) && isnothing(grads[6])
    end
    @test continuous_iql_loss([2],[3],[1],p,a,[1],[2];beta=0).actor_loss ≈ nll
    @test continuous_iql_loss([2],[3],[1],p,a,[1],[2];beta=1000,max_weight=4).actor_loss ≈ 4nll
    @test continuous_awac_loss([2],[3],p,a,[1],[1];lambda=1e-5,max_weight=4).actor_loss ≈ 4nll
    @test continuous_iql_loss([2],[3],[2],p,a,[1],[1];expectile=0.75).value_loss ≈ 0.25
end

function continuous_offline_fixture(iql)
    base = (q1=Dense(Float32[1 1],false), q2=Dense(Float32[0.5 -1],false),
            actor=Dense(zeros(Float32,2,1),false))
    models = iql ? (;base...,value=Dense(fill(0.25f0,1,1),false)) : base
    target = (q1=Dense(Float32[-1 1],false),q2=Dense(Float32[0.5 -2],false))
    data = (Float32[1 -1],Float32[1 0.5],Float32[1,-0.25],Float32[2 NaN],[false,true])
    opt = Flux.setup(Descent(0.01f0),models)
    return models,target,opt,data
end

@testset "Continuous offline backups, target blending and seeded samples" begin
    for iql in (true,false)
        models,target,opt,data = continuous_offline_fixture(iql)
        old, frozen = deepcopy(models),deepcopy(target)
        step = iql ? continuous_iql_update! : continuous_awac_update!
        options = iql ? (;) : (;rng=MersenneTwister(91),samples=3)
        report = step(models,target,opt,data...;discount=0.5,tau=0.25,options...)
        @test isfinite(report.loss)
        @test models.actor.weight != old.actor.weight
        if iql
            @test report.targets == [1.25,-0.25]
            @test report.target_q == [-1.5,-1.5]
            @test models.value.weight != old.value.weight
        else
            # One live successor only. The next draws estimate the online
            # baseline, taking the lower critic separately at each action.
            rng = MersenneTwister(91)
            next_a = tanh.(randn(rng,Float32,1,1,3))
            @test report.targets ≈ Float32[1+0.5*mean(-2 .+ next_a),-0.25] atol=1e-6
            draws = tanh.(randn(rng,Float32,1,2,3))
            for j in 1:2
                x = data[1][j]
                a = draws[1,j,:]
                @test report.baseline[j] ≈ mean(min.(x .+ a,0.5x .- a)) atol=1e-6
            end
            m,t,o,d = continuous_offline_fixture(false)
            @test report == step(m,t,o,d...;discount=0.5,tau=0.25,samples=3,rng=MersenneTwister(91))
            @test Flux.trainables(m) == Flux.trainables(models)
        end
        for id in (:q1,:q2)
            @test models[id].weight != old[id].weight
            @test target[id].weight ≈ 0.75 .* frozen[id].weight .+ 0.25 .* models[id].weight
        end
        data[4] .= NaN32
        @test step(models,target,opt,data...;discount=0,tau=1,options...).targets == data[3]
        @test target.q1.weight == models.q1.weight && target.q2.weight == models.q2.weight
    end
end

@testset "Reject invalid continuous offline data before mutating networks" begin
    for iql in (true,false)
        m,t,o,d = continuous_offline_fixture(iql)
        step = iql ? continuous_iql_update! : continuous_awac_update!
        before = copy.(Flux.trainables((m,t)))
        for bad in ((;tau=0),(;max_weight=NaN),(;discount=-1))
            @test_throws ArgumentError step(m,t,o,d...;bad...)
        end
        if iql
            @test_throws ArgumentError step(m,t,o,d...;beta=-1)
            @test_throws ArgumentError step(m,t,o,d...;expectile=1)
        else
            @test_throws ArgumentError step(m,t,o,d...;samples=false)
            rng = MersenneTwister(91)
            @test_throws ArgumentError step(m,t,o,d...;rng,lambda=0)
            @test_throws ArgumentError step(m,t,o,d...;rng,max_weight=-1)
            @test rand(rng) == rand(MersenneTwister(91))
        end
        @test_throws ArgumentError step(m,(;m.q1,m.q2),o,d...)
        @test_throws DimensionMismatch step(m,t,o,d[1],zeros(1,3),d[3:end]...)
        d[4][1] = NaN32
        @test_throws ArgumentError step(m,t,o,d...)
        @test Flux.trainables((m,t)) == before
    end
end
