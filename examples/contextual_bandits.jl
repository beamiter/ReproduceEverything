# julia -O0 --startup-file=no --project=rl examples/contextual_bandits.jl
module RotatingArms
using Random, Statistics, Printf
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

# Five slots contain new angles each round. Only the displayed features
# predict reward. All policies see the same table of potential outcomes.
function trial(seed)
    env = MersenneTwister(seed)
    draw = MersenneTwister(seed+1000)
    policies = (UCB1(5),LinUCB(3;alpha=0.7),LinearThompson(3;scale=0.5))
    losses = zeros(3)
    for _ in 1:800
        angles = 2π .* rand(env,5)
        x = vcat(ones(1,5),cos.(angles)',sin.(angles)')
        means = vec([0.5 0.3 0.25]*x)
        outcomes = rand(env,5) .< means
        for (i,agent) in pairs(policies)
            if agent isa UCB1
                a = select_action(agent)
                bandit_update!(agent,a,outcomes[a])
            else
                a = select_action(agent,x;rng=draw)
                bandit_update!(agent,x,a,outcomes[a])
            end
            losses[i] += maximum(means)-means[a]
        end
    end
    return losses
end

function run()
    results = stack(trial(seed) for seed in 7261:7270)
    println("rounds=800 slots=5 seeds=7261:7270")
    for (i,label) in enumerate(("UCB1","LinUCB","LinearThompson"))
        regret = results[i,:]
        @printf("%s pseudo_regret mean=%.6f min=%.6f max=%.6f\n",
                label,mean(regret),extrema(regret)...)
    end
    @assert all(0 .<= results) && maximum(results[2:3,:]) < minimum(results[1,:])/2
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && RotatingArms.run()
