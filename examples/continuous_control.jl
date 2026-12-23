# julia --startup-file=no --project=rl examples/continuous_control.jl [--smoke]
module ContinuousControl
import Flux
using LinearAlgebra: BLAS
using Random
using Statistics: mean
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

# A two-step scalar regulator with a known optimal return. The stage is an
# observed feature. For |x|, |u| <= 1 the successor always stays in [-1,1].
const A, B, R, GAMMA = 0.6f0, 0.4f0, 0.2f0, 0.9f0
next(x,u) = A .* x .+ B .* u
cost(x,u) = next(x,u).^2 .+ R .* u.^2
state(x,stage) = vcat(reshape(x,1,:), fill(Float32(stage),1,length(x)))

function replay(seed, n)
    rng = MersenneTwister(seed)
    x, u = 2 .* rand(rng,Float32,n) .- 1, 2 .* rand(rng,Float32,n) .- 1
    done = rand(rng,Bool,n)
    states = vcat(reshape(x,1,:), reshape(ifelse.(done,1f0,-1f0),1,:))
    successors = state(next(x,u),1)
    successors[:,done] .= NaN32
    return (;states, actions=reshape(u,1,:), rewards= -cost(x,u), successors, done)
end

function evaluate(policy)
    x = collect(range(-1f0,1f0; length=201))
    u1 = vec(policy(state(x,-1)))
    y = next(x,u1)
    u2 = vec(policy(state(y,1)))
    return mean(cost(x,u1) .+ GAMMA .* cost(y,u2))
end

# Backward induction for min c*(Ax+Bu)^2 + R*u^2.
gain(c) = c*A*B/(R+c*B^2)
function optimal(states)
    p2 = A^2 * R/(R+B^2)
    k = ifelse.(states[2,:] .< 0, gain(1+GAMMA*p2), gain(1f0))
    return -k .* states[1,:]
end

policy(agent::TD3Agent, x) = td3_action(agent,x)
policy(agent::SACAgent, x) = sac_action(agent,x; deterministic=true)
train!(agent::TD3Agent, batch...; rng) = td3_update!(agent,batch...; rng)
train!(agent::SACAgent, batch...; rng) = sac_update!(agent,batch...; rng)

function fit(kind, seed, steps)
    # Identical replay and minibatch streams for both methods. Keep policy
    # randomness independent of the sampled transitions.
    data = replay(seed,4096)
    draw, noise = MersenneTwister(seed+1), MersenneTwister(seed+2)
    Random.seed!(seed)
    critic() = build_mlp(3,(32,32),1)
    c1, c2 = critic(), critic()
    actor = Flux.Chain(Flux.Dense(2=>24,tanh),Flux.Dense(24=>(kind==:td3 ? 1 : 2)))
    kwargs = (;discount=GAMMA, tau=0.02f0, actor_lr=0.002f0, critic_lr=0.003f0)
    agent = if kind == :td3
        TD3Agent(actor,c1,c2; kwargs..., policy_noise=0.1f0)
    elseif kind == :sac
        SACAgent(actor,c1,c2; kwargs..., alpha=0.02f0, automatic_entropy=true)
    else
        error("expected :td3 or :sac")
    end
    measure() = evaluate(x -> policy(agent,x))
    initial = measure()
    for _ in 1:steps
        i = rand(draw,1:length(data.rewards),128)
        train!(agent, data.states[:,i], data.actions[:,i], data.rewards[i],
               data.successors[:,i], data.done[i]; rng=noise)
    end
    return (;kind,seed,steps,initial,final=measure())
end

function run(args=ARGS)
    isempty(args) || args == ["--smoke"] || error("only --smoke is supported")
    BLAS.set_num_threads(1)
    optimum = evaluate(optimal)
    zero_action = evaluate(x -> zeros(Float32,size(x,2)))
    println("Julia=",VERSION," Flux=",pkgversion(Flux)," optimal=",optimum," zero_action=",zero_action)
    seeds = isempty(args) ? (9840,9841,9842) : (9840,)
    for kind in (:td3,:sac), seed in seeds
        result = fit(kind,seed,1000)
        println(result)
        flush(stdout)
        @assert optimum - 1f-6 <= result.final < zero_action
        @assert result.final < result.initial
    end
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && ContinuousControl.run()
