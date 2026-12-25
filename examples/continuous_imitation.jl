# julia -O0 --startup-file=no --project=rl examples/continuous_imitation.jl
module ContinuousImitation
using Flux, Random, Statistics, Printf, LinearAlgebra
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

# Two equally likely signals, one normalized continuous action, then exit.
# There is no task reward. The expert copies the signal. The replay comes
# from a fixed learner that always does the opposite.
const ROUNDS = 300
const N = 128
const X = repeat(Float32[-1 1],1,N÷2)
episode(a) = (states=X,actions=a,next_states=fill(NaN32,1,N),terminated=trues(N))
const EXPERT = episode(copy(X))

# Input is [signal; action]. A single bilinear feature can represent
# either sign of the correlation. All its weights start at zero.
interaction(x) = x[1:1,:] .* x[2:2,:]
scorer() = Chain(interaction,Dense(zeros(Float32,1,1),zeros(Float32,1)))
actor() = Dense(zeros(Float32,2,1),Float32[0,-1])

function sqil()
    agent = SACAgent(actor(),scorer(),scorer();alpha=0.03,actor_lr=0.02,critic_lr=0.03)
    replay = episode(-X)
    rng = MersenneTwister(6621)
    for _ in 1:ROUNDS
        stats = continuous_sqil_update!(agent,EXPERT,replay;rng)
        @assert stats.targets == stats.rewards
    end
    # Equal numbers of labels 1 at s*a=1 and 0 at s*a=-1 pin down the
    # affine critic Q(s,a) = (1+s*a)/2. Check intermediate actions too.
    a = reshape(collect(-1f0:0.125f0:1f0),1,:)
    sa = vcat(ones(Float32,size(a)),a)
    q_error = maximum(maximum(abs,q(sa) .- (1 .+ a)./2) for q in agent.critics)
    @printf("SQIL max_Q_error=%.8f\n",q_error)
    @assert q_error < 0.001
    return agent.actor
end

function gail()
    model = (actor=actor(),value=Dense(zeros(Float32,1,1),zeros(Float32,1)))
    disc = scorer()
    opt = Flux.setup(Adam(0.02f0),model)
    dopt = Flux.setup(Descent(0.15f0),disc)
    rng = MersenneTwister(6622)
    for _ in 1:ROUNDS
        samples = continuous_ppo_sample(model,X;rng)
        rollout = (states=X,pre_tanh=samples.pre_tanh,terminated=trues(N))
        stats = continuous_gail_update!(model,disc,opt,dopt,EXPERT,rollout;epochs=2,rng)
        @assert stats.ppo.updates == 2 && isfinite(stats.ppo.final.loss)
    end
    positive = first(continuous_gail_rewards(disc,X,X))
    negative = first(continuous_gail_rewards(disc,X,-X))
    @printf("GAIL reward_match=%.6f reward_opposite=%.6f\n",positive,negative)
    @assert positive > negative
    return model.actor
end

function evaluate(label,policy)
    model = (actor=policy,)
    actions = continuous_offline_action(model,Float32[-1 1];deterministic=true)
    # Use the same independent noise draws for all three evaluations.
    x = repeat(Float32[-1 1],1,4096)
    draws = continuous_offline_action(model,x;deterministic=false,rng=MersenneTwister(6623))
    error = mean(abs,Float64.(x .- draws))
    @printf("%s actions=(%.6f,%.6f) sampled_MAE=%.6f\n",label,actions...,error)
    return (;actions,error)
end

function run()
    BLAS.set_num_threads(1)
    println("rounds=",ROUNDS," examples_per_source=",N," evaluation_draws=8192")
    initial = evaluate("initial",actor())
    for (label,train) in (("SQIL",sqil),("GAIL",gail))
        result = evaluate(label,train())
        @assert result.actions[1] < -0.85 && result.actions[2] > 0.85
        @assert result.error < 0.15 && result.error < initial.error
    end
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && ContinuousImitation.run()
