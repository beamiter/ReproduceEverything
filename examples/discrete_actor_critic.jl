# julia -O0 --startup-file=no --project=rl examples/discrete_actor_critic.jl
module DiscreteActorCritic
using Flux, LinearAlgebra
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

const START = Float32[1,0]
const SECOND = Float32[0,1]
const DISCOUNT = 0.9
const TEMPERATURE = 0.5

function records()
    # The log favors action 1 by 3:1 at both states. At START it pays
    # 0.5 immediately. Action 2 goes to SECOND where action 2 pays 1.
    terminal = fill(NaN32,2)
    data = Transition{Vector{Float32}}[]
    for _ in 1:3
        push!(data,Transition(START,1,0.5,terminal,true))
        push!(data,Transition(SECOND,1,0,terminal,true))
    end
    push!(data,Transition(START,2,0,SECOND,false))
    push!(data,Transition(SECOND,2,1,terminal,true))
    return data
end

function reference(method)
    # SAC fits Boltzmann probabilities. For AWAC the baseline cancels at
    # each state, leaving observed counts times exp(Q/lambda). With the
    # default cap 100 no weight clips here (all advantages are at most 1).
    prior = method == :sac ? 1 : 3
    second_probability = 1 / (1 + prior * exp(-1 / TEMPERATURE))
    value = method == :sac ? TEMPERATURE * log1p(exp(1 / TEMPERATURE)) : second_probability
    delayed_q = DISCOUNT * value
    start_probability = 1 / (1 + prior * exp((0.5 - delayed_q) / TEMPERATURE))
    return [start_probability,second_probability], [0.5 0.; delayed_q 1.]
end

function train(method, data)
    table(v) = Dense(fill(Float32(v),2,2),false)
    models = (q1=table(0),q2=table(0.25),actor=table(0))
    target = deepcopy((; models.q1, models.q2))
    opt = Flux.setup(Descent(1f0),models)
    for _ in 1:300
        stats = if method == :sac
            discrete_sac_update!(models,target,opt,data; discount=DISCOUNT,tau=0.25,alpha=TEMPERATURE)
        else
            awac_update!(models,target,opt,data; discount=DISCOUNT,tau=0.25,lambda=TEMPERATURE)
        end
        @assert isfinite(stats.loss)
    end
    states = hcat(START,SECOND)
    p = softmax(models.actor(states); dims=1)[2,:]
    exact, q = reference(method)
    policy_error = maximum(abs,p .- exact)
    q_error = max(maximum(abs,models.q1(states) .- q),maximum(abs,models.q2(states) .- q))
    println(method," P(action=2)=",p," exact=",exact," policy_error=",policy_error," Q_error=",q_error)
    @assert policy_error < 1e-4 && q_error < 1e-4
    return p
end

function run()
    BLAS.set_num_threads(1)
    data = records()
    fraction = count(t -> t.action == 2,data) / length(data)
    println("transitions=",length(data)," full_batch_updates=300 logged_fraction(action=2)=",fraction)
    sac = train(:sac,data)
    awac = train(:awac,data)
    @assert awac[1] < 0.5 < sac[1]
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && DiscreteActorCritic.run()
