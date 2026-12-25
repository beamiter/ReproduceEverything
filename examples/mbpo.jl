# julia -O0 --startup-file=no --project=rl examples/mbpo.jl
module ModelBranches
using Flux, Random, Statistics, Printf
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

# Bring the position close to zero with normalized continuous actions.
const GAMMA = 0.8f0
advance(x,u) = 0.65f0 .* x .+ 0.75f0 .* u
cost(y,u) = y.^2 .+ 0.1f0 .* u.^2
terminal(x,u,y) = abs(only(y)) < 0.08f0

function replay(seed,n)
    rng = MersenneTwister(seed)
    raw = 2f0 .* rand(rng,Float32,1,n) .- 1f0
    x = copysign.(0.08f0 .+ 0.92f0 .* abs.(raw),raw)
    u = 2f0 .* rand(rng,Float32,1,n) .- 1f0
    y = advance(x,u)
    return (;states=x,actions=u,rewards=-vec(cost(y,u)),next_states=y,
            terminated=vec(abs.(y) .< 0.08f0))
end

# Polynomial features can represent both the true delta and the reward.
function features(z)
    x,u = z[1:1,:],z[2:2,:]
    return vcat(x,u,x.^2,x .* u,u.^2)
end
network(rows) = Chain(features,Dense(zeros(Float32,rows,5),zeros(Float32,rows)))

function model_error(ensemble,data)
    input = vcat(data.states,data.actions)
    prediction = mean(m(input)[1:2,:] for m in ensemble.models)
    truth = vcat(data.next_states .- data.states,reshape(data.rewards,1,:))
    return sqrt(mean(abs2,prediction .- truth))
end

# Closed-loop evaluation uses only true dynamics, never model predictions.
function evaluate(agent)
    costs = Float64[]
    for sign in (-1,1), start in range(0.1f0,1f0;length=50)
        x = sign * start
        total = 0.
        for t in 1:6
            u = only(sac_action(agent,fill(x,1,1);deterministic=true))
            x = advance(x,u)
            total += GAMMA^(t-1) * cost(x,u)
            abs(x) < 0.08f0 && break
        end
        push!(costs,total)
    end
    return mean(costs)
end

function run()
    real,held = replay(801,320),replay(802,128)
    ensemble = MBPOEnsemble(ntuple(_ -> network(4),3);learning_rate=0.03,min_log_std=-3)
    initial = model_error(ensemble,held)
    mbpo_fit!(ensemble,real;epochs=240,rng=MersenneTwister(803))
    fitted = model_error(ensemble,held)
    @printf("real=320 held_out=128 ensemble=3 initial_RMSE=%.8g fitted_RMSE=%.8g\n",initial,fitted)
    flush(stdout)
    actor = Dense(zeros(Float32,2,1),Float32[0,-0.6])
    agent = SACAgent(actor,network(1),network(1);discount=GAMMA,alpha=0.02,tau=0.05,
                     actor_lr=0.01,critic_lr=0.02)
    before = evaluate(agent)
    draw,mix = MersenneTwister(804),MersenneTwister(805)
    generated = stopped = 0
    for _ in 1:20
        synthetic = mbpo_rollout(ensemble,agent,real;starts=64,horizon=3,terminate=terminal,rng=draw)
        generated += length(synthetic.rewards)
        stopped += count(synthetic.terminated)
        for _ in 1:10
            mbpo_update!(agent,real,synthetic;real_count=32,model_count=32,rng=mix)
        end
    end
    after = evaluate(agent)
    @printf("branches=1280 generated=%d terminated=%d SAC_updates=200 real_per_batch=32 model_per_batch=32\n",
            generated,stopped)
    @printf("true_dynamics_cost initial=%.8g final=%.8g\n",before,after)
    @assert fitted < 0.08 && fitted < initial
    @assert 1280 <= generated < 3840 && stopped > 0
    @assert 0 <= after < before / 2
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && ModelBranches.run()
