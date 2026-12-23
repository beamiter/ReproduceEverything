# julia -O0 --startup-file=no --project=rl examples/bandit_exploration.jl
module BanditExploration
using Random, Statistics
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

const PROBS = [0.1, 0.3, 0.55, 0.8]
const HORIZON = 1000
const TRIALS = 100

function trial(bandit, potential, seed)
    rng = MersenneTwister(seed)
    regret = 0.0
    best = wins = 0
    for t in axes(potential,2)
        arm = select_action(bandit; rng)
        reward = potential[arm,t]
        bandit_update!(bandit, arm, reward)
        regret += maximum(PROBS) - PROBS[arm]
        best += arm == argmax(PROBS)
        wins += reward
    end
    return (;regret,best,wins)
end

function run()
    k = length(PROBS)
    uniform = round(HORIZON * (maximum(PROBS)-mean(PROBS)); digits=6)
    println("trials=",TRIALS," horizon=",HORIZON," probabilities=",PROBS,
            " expected_uniform_regret=",uniform)
    for create in (UCB1, BernoulliThompson, EXP3)
        stats = map(1:TRIALS) do i
            # Pre-generate the four possible outcomes at each time. Each
            # policy observes only its selected reward on this same tape.
            potential = rand(MersenneTwister(12000+i),k,HORIZON) .< PROBS
            trial(create(k),potential,13000+i)
        end
        regret = mean(s -> s.regret,stats)
        best = mean(s -> s.best,stats)/HORIZON
        println(nameof(create)," mean_reward=",round(mean(s -> s.wins,stats)/HORIZON;digits=6),
                " best_fraction=",best," mean_pseudo_regret=",round(regret;digits=4))
        @assert 0 <= regret < uniform && best > 1/k
    end
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && BanditExploration.run()
