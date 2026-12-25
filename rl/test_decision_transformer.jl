using Test, Random, Flux
using Statistics: mean

dt_fixture() = DecisionTransformer(2,3;hidden_dim=8,nheads=2,max_timestep=8,
                                    rng=MersenneTwister(610))

@testset "Decision Transformer causal interleaving and prefix execution" begin
    m = dt_fixture()
    x = Float32[1 0 1 0; 0 1 -1 0.5]
    a, r = [1,2,3,1], Float32[2,1,0,-1]
    scores = decision_transformer_logits(m,x,a,r)
    @test size(scores) == (3,4)
    for t in eachindex(a)
        # Mutate the current label plus every future modality.
        s, ids, rtg = copy(x),copy(a),copy(r)
        ids[t:end] .= mod1.(a[t:end] .+ 1,3)
        s[:,t+1:end] .+= 4
        rtg[t+1:end] .-= 3
        altered = decision_transformer_logits(m,s,ids,rtg)
        @test altered[:,1:t] ≈ scores[:,1:t] atol=1e-6
        short = decision_transformer_logits(m,x[:,1:t],a[1:t],r[1:t])
        @test short ≈ scores[:,1:t] atol=1e-5
        chosen = decision_transformer_action(m,x[:,1:t],a[1:t-1],r[1:t])
        @test chosen == argmax(scores[:,t])
    end
    # The previous action, current RTG, state and absolute time are visible.
    past = decision_transformer_logits(m,x,[2,2,3,1],r)
    @test past[:,1] ≈ scores[:,1]
    @test !isapprox(past[:,2],scores[:,2])
    @test !isapprox(decision_transformer_logits(m,x,a,zero(r))[:,1],scores[:,1])
    @test !isapprox(decision_transformer_logits(m,zero(x),a,r)[:,1],scores[:,1])
    @test !isapprox(decision_transformer_logits(m,x,a,r;timesteps=3:6),scores)
    rng = MersenneTwister(611)
    probe = copy(rng)
    decision_transformer_action(m,x,a[1:3],r;rng)
    sampled = decision_transformer_action(m,x,a[1:3],r;rng,deterministic=false)
    @test sampled == sample_categorical(probe,softmax(scores[:,end]))
    @test rand(rng) == rand(probe)
end

@testset "Decision Transformer padding, masked NLL and real attention updates" begin
    model = dt_fixture()
    replica = dt_fixture()
    @test Flux.trainables(model) == Flux.trainables(replica)
    # Left, right and internal padding plus a fully padded batch column.
    x = fill(NaN32,2,5,3)
    a, r, times = zeros(Int,5,3),fill(Inf32,5,3),fill(-1,5,3)
    x[:,2:4,1] .= Float32[1 -1 0; 0 0.5 1]
    x[:,[1,3],2] .= Float32[-1 0; 0.5 1]
    a[2:4,1] .= [1,2,3]
    a[[1,3],2] .= [2,3]
    r[2:4,1] .= [0.3,1,0.5]
    r[[1,3],2] .= [2,1.5]
    times[2:4,1] .= 3:5
    times[[1,3],2] .= 4:5
    valid = a .!= 0
    logits = decision_transformer_logits(model,x,a,r;timesteps=times,valid)
    defaults = decision_transformer_logits(model,x,a,r;valid)
    @test size(logits) == (3,5,3)
    @test iszero(reshape(logits,3,:)[:,vec(.!valid)])
    for j in 1:2
        ids = findall(valid[:,j])
        fields = (x[:,ids,j],a[ids,j],r[ids,j])
        single = decision_transformer_logits(model,fields...;timesteps=times[ids,j])
        @test logits[:,ids,j] ≈ single atol=1e-5
        @test defaults[:,ids,j] ≈ decision_transformer_logits(model,fields...) atol=1e-5
    end
    probs = softmax(Float64.(reshape(logits,3,:)[:,vec(valid)]);dims=1)
    labels = a[valid]
    truth = -mean(log(probs[labels[i],i]) for i in eachindex(labels))
    @test decision_transformer_loss(model,x,a,r;timesteps=times,valid) ≈ truth
    opt = Flux.setup(Descent(0.02f0),model)
    old = decision_transformer_update!(model,opt,x,a,r;timesteps=times,valid)
    @test old ≈ truth
    expected = vec(mean(probs .- ((1:3) .== labels');dims=2))
    @test model.head.bias ≈ -0.02 .* expected atol=1e-6
    @test model.attention.q_proj.weight != replica.attention.q_proj.weight
    @test model.attention.v_proj.weight != replica.attention.v_proj.weight
    @test model.rtg.weight != replica.rtg.weight
    @test model.time.weight != replica.time.weight
    @test model.action.weight != replica.action.weight
    # ID 3 occurs only at the end of each trajectory. No prediction can
    # attend to that label. Padded keys cannot train time embedding 1.
    @test model.action.weight[:,3] == replica.action.weight[:,3]
    @test model.time.weight[:,1] == replica.time.weight[:,1]
    @test all(p -> all(isfinite,p),Flux.trainables(model))
    # Changing every padding sentinel must preserve the entire update.
    x[isnan.(x)] .= -91
    r[.!valid] .= 7
    a[.!valid] .= 3
    times[.!valid] .= 6
    opt2 = Flux.setup(Descent(0.02f0),replica)
    @test decision_transformer_update!(replica,opt2,x,a,r;timesteps=times,valid) == old
    @test Flux.trainables(replica) == Flux.trainables(model)
end

@testset "Decision Transformer validation before optimizer mutation" begin
    for invalid in ((;hidden_dim=1),(;nheads=0),(;hidden_dim=7,nheads=2),(;max_timestep=true))
        @test_throws ArgumentError DecisionTransformer(2,3;invalid...)
    end
    model = dt_fixture()
    opt = Flux.setup(Descent(0.1f0),model)
    initial = copy.(Flux.trainables(model))
    x,a,r = ones(Float32,2,2),[1,2],[2.,1.]
    train(s,a,g;kws...) = decision_transformer_update!(model,opt,s,a,g;kws...)
    for invalid in ((;timesteps=[1,1]),(;timesteps=[3,2]),(;timesteps=[0,1]),
                    (;timesteps=[8,9]),(;valid=falses(2)),(;valid=[1,2]))
        @test_throws ArgumentError train(x,a,r;invalid...)
    end
    @test_throws ArgumentError train(x,[0,1],r)
    @test_throws ArgumentError train(x,[1,4],r)
    @test_throws ArgumentError train(x,a,[1.,Inf])
    @test_throws ArgumentError train(fill(NaN,2,2),a,r)
    @test_throws DimensionMismatch train(x,a,[1.])
    @test_throws DimensionMismatch train(x[1:1,:],a,r)
    @test_throws DimensionMismatch decision_transformer_action(model,x,a,r)
    @test_throws ArgumentError decision_transformer_action(model,x,[true],r)
    @test Flux.trainables(model) == initial
end
