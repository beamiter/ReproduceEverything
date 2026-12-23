using Test, Flux, Random
using Statistics: mean

function continuous_ppo_fixture()
    actor = Flux.Dense(Float32[0.2 -0.3;0.1 0.2],Float32[0,-0.4])
    value = Flux.Dense(Float32[0.2 -0.1],Float32[0.1])
    return (;actor,value)
end

@testset "Continuous PPO fixed-action density and gradient" begin
    p = [0.3 -0.6;0.5 0.1;-0.3 -1.0;0.1 0.4]
    u = [0.2 -0.9;0.6 0.5]
    mu, sigma = p[1:2,:], exp.(p[3:4,:])
    z = (u .- mu) ./ sigma
    direct = -0.5 .* (log(2π) .+ z.^2) .- log.(sigma) .- log.(1 .- tanh.(u).^2)
    @test continuous_ppo_logprobs(p,u) ≈ vec(sum(direct;dims=1)) atol=1e-12
    # This derivative holds the old action fixed, including its Jacobian.
    g = only(Flux.gradient(x -> sum(continuous_ppo_logprobs(x,u)),p))
    @test g ≈ vcat(z ./ sigma,z.^2 .- 1) atol=1e-11
    @test continuous_ppo_logprobs(p,u) ≈ sac_sample(p,z).logprobs
    @test_throws DimensionMismatch continuous_ppo_logprobs(p,u[1:1,:])
    @test_throws ArgumentError continuous_ppo_logprobs(p,fill(NaN,2,2))

    model = continuous_ppo_fixture()
    model.actor.weight .= 0
    model.actor.bias .= [100,-20]
    x = ones(Float32,2,4)
    rng = MersenneTwister(192)
    saved = copy(rng)
    deterministic = continuous_ppo_sample(model,x;deterministic=true,rng)
    @test deterministic.pre_tanh == fill(100.,1,4)
    @test rand(rng)==rand(saved)
    old = continuous_ppo_sample(model,x;rng)
    @test old==continuous_ppo_sample(model,x;rng=saved)
    @test all(isone,old.actions) && all(isfinite,old.logprobs)
    @test old.pre_tanh != deterministic.pre_tanh
    @test old.logprobs==continuous_ppo_logprobs(model.actor(x),old.pre_tanh)
end

@testset "Continuous PPO policy, value clipping and squashed entropy" begin
    p = zeros(2,3)
    u = [0.4 0.6 -0.2]
    new = continuous_ppo_logprobs(p,u)
    old = new .- log.([2.0,0.3,1.0])
    fields = ([0.8,-0.4,0.2],u,old,zeros(3),[1,-1,0],[1,-1,2])
    out = continuous_ppo_loss(p,fields...)
    @test out.policy_loss ≈ -mean([1.2,-0.8,2.])
    @test out.value_loss ≈ 0.5 * mean([0.8^2,0.8^2,0.2^2])
    @test out.loss ≈ out.policy_loss + 0.5 * out.value_loss
    @test out.clip_fraction ≈ 2/3
    @test out.approximate_kl ≈ mean([1-log(2),-0.7-log(0.3),0.])
    @test out.entropy === nothing
    # The positive and negative advantages in columns one and two are
    # clipped on opposite sides. Only the third draw contributes a score.
    grad = only(Flux.gradient(x -> continuous_ppo_loss(x,fields...).loss,p))
    @test iszero(grad[:,1:2])
    @test grad[:,3] ≈ (-2/3) .* [u[3],u[3]^2-1]
    noise = [-0.1 0.3 0.8]
    bonus = continuous_ppo_loss(p,fields...;entropy_coefficient=0.01,entropy_noise=noise)
    @test bonus.entropy ≈ -mean(sac_sample(p,noise).logprobs)
    @test bonus.loss ≈ out.loss - 0.01 * bonus.entropy
    @test_throws ArgumentError continuous_ppo_loss(p,fields...;entropy_coefficient=1.)
    for bad in ((;value_clip=-1),(;entropy_coefficient=NaN),(;value_coefficient=-0.5),(;clip_ratio=0))
        @test_throws ArgumentError continuous_ppo_loss(p,fields...;bad...)
    end
end

@testset "Continuous PPO padded rollout, shuffled epochs and stale-policy stopping" begin
    rng = MersenneTwister(101)
    x = randn(rng,Float32,2,6)
    model = continuous_ppo_fixture()
    draw = continuous_ppo_sample(model,x;rng)
    advantage = Float32[0.4,-0.6,0.1,0.3,-0.8,0.2]
    fields = (x,draw.pre_tanh,draw.logprobs,draw.values,draw.values .+ advantage,advantage)
    compact = map(a -> ndims(a)==2 ? a[:,1:5] : a[1:5],fields)
    padded = map(fields) do a
        b = copy(a)
        b[end] = NaN
        ndims(a)==2 ? reshape(b,size(b,1),2,3) : reshape(b,2,3)
    end
    valid = trues(2,3)
    valid[end] = false
    initial = deepcopy(model)
    replica = deepcopy(model)
    opt = Flux.setup(Flux.Adam(0.003f0),model)
    opt2 = Flux.setup(Flux.Adam(0.003f0),replica)
    opts = (;epochs=3,batch_size=2,max_grad_norm=0.005,entropy_coefficient=0.01)
    report = continuous_ppo_update!(model,opt,padded...;valid,rng=MersenneTwister(77),opts...)
    replay = continuous_ppo_update!(replica,opt2,compact...;rng=MersenneTwister(77),opts...)
    @test report==replay && opt==opt2
    @test report.samples==5 && report.epochs==3 && report.updates==9
    @test !report.early_stopped && report.clipped_steps>0
    @test report.max_gradient_norm>0.005 && 0<report.min_gradient_scale<1
    @test report.initial.approximate_kl < 1e-12 && isfinite(report.final.loss)
    @test Flux.trainables(model)==Flux.trainables(replica)
    @test model.actor.weight != initial.actor.weight && model.value.weight != initial.value.weight
    @test compact[3]==draw.logprobs[1:5] && compact[4]==draw.values[1:5]

    saved = deepcopy(model)
    saved_opt = deepcopy(opt)
    compact[3] .-= 2
    stopped = continuous_ppo_update!(model,opt,compact...;target_kl=0.001,rng)
    @test stopped.early_stopped && stopped.updates==stopped.epochs==0
    @test stopped.initial==stopped.final && stopped.initial.approximate_kl>0.001
    @test_throws ArgumentError continuous_ppo_update!(model,opt,padded...;rng)
    @test_throws ArgumentError continuous_ppo_update!(model,opt,padded...;valid=falses(2,3),rng)
    @test_throws DimensionMismatch continuous_ppo_update!(model,opt,x,draw.actions[:,1:5],fields[3:end]...;rng)
    for invalid in ((;epochs=0),(;batch_size=0),(;max_grad_norm=0.),(;target_kl=-1.))
        @test_throws ArgumentError continuous_ppo_update!(model,opt,compact...;invalid...,rng)
    end
    @test Flux.trainables(model)==Flux.trainables(saved) && saved_opt==opt
end
