# julia -O0 --startup-file=no --project=rl examples/rl2.jl
module HiddenArmStudy
using Flux, Random, Printf, LinearAlgebra
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

# Two episodes per task. First pull a hidden two-arm bandit, then take
# an irrelevant action with no reward. A new episode asks for one more
# pull of the SAME bandit. The observation encodes the stage only.
function histories()
    paths = [(arm,i,j,k) for arm in 1:2 for i in 1:2 for j in 1:2 for k in 1:2]
    obs = repeat(Matrix{Float32}(I,3,3),1,1,length(paths))
    actions = stack([i,j,k] for (_,i,j,k) in paths)
    rewards = stack(Float32[i==arm,0,k==arm] for (arm,i,_,k) in paths)
    ends = repeat([false,true,true],1,length(paths))
    return (;obs,actions,rewards,ends)
end

function distribution(model,data; reset=false, random_middle=false)
    starts = reset ? repeat([true,false,true],1,size(data.actions,2)) : nothing
    z = rl2_logits(model,data...;task_starts=starts)
    p = softmax(Float64.(z);dims=1)
    # Probability of the task times all three conditional action probabilities.
    weights = [0.5 * prod(random_middle && t==2 ? 0.5 : p[data.actions[t,b],t,b] for t in 1:3)
               for b in axes(data.actions,2)]
    @assert sum(weights) ≈ 1
    return weights, data.rewards*weights
end

function run()
    BLAS.set_num_threads(1)
    model = RL2Policy(3,2;hidden_dim=16,rng=MersenneTwister(493))
    opt = Flux.setup(Adam(0.02f0),model)
    data = histories()
    _, initial = distribution(model,data)
    for _ in 1:150
        weights,_ = distribution(model,data)
        report = rl2_update!(model,opt,data...;weights)
        @assert isfinite(report.loss)
    end
    _, learned = distribution(model,data)
    _, reset = distribution(model,data;reset=true)
    # Prevent using the irrelevant action itself as a memory channel.
    _, randomized = distribution(model,data;random_middle=true)
    @printf("paths=16 updates=150 first_pull=%.7f initial_second=%.7f\n",learned[1],initial[3])
    @printf("second_pull retained=%.7f reset=%.7f uniform_middle=%.7f\n",
            learned[3],reset[3],randomized[3])
    @printf("total_reward=%.7f optimal=1.5\n",sum(learned))
    @assert learned[1] ≈ 0.5 && reset[3] ≈ 0.5
    @assert learned[3] > 0.98 && learned[3] > initial[3]
    @assert randomized[3] > 0.95
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && HiddenArmStudy.run()
