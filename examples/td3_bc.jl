# julia -O0 --startup-file=no --project=rl examples/td3_bc.jl
module OfflineTD3
using Flux
using LinearAlgebra: BLAS
using Statistics: mean
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

# In this one-step task the log contains only the optimal actions u=s/2.
# Every recorded reward is 1. The initial Q(s,u)=0.5+s*u fits that data
# exactly but extrapolates incorrectly off the data. No gradient on logged
# actions can correct its slope. Evaluate using the true reward function.
features(x) = x[1:1,:] .* x[2:2,:]
critic() = Chain(features,Dense(ones(Float32,1,1),Float32[0.5]))

function fit(alpha)
    s = Float32[-1 1]
    logged = 0.5f0 .* s
    data = (s,logged,ones(Float32,2),fill(NaN32,1,2),trues(2))
    agent = TD3Agent(Dense(zeros(Float32,1,1),false),critic(),critic();actor_lr=0.03)
    for _ in 1:400
        stats = isnothing(alpha) ? td3_update!(agent,data...) : td3_bc_update!(agent,data...;alpha)
        @assert stats.critic1_loss == stats.critic2_loss == 0
    end
    u = td3_action(agent,s)
    @assert u[1] ≈ -u[2]
    reward = 1 - mean(abs2,u .- logged)
    println("alpha=",something(alpha,"TD3")," action_at_1=",u[2]," mean_reward=",reward)
    return u[2], reward
end

function run()
    BLAS.set_num_threads(1)
    plain, r0 = fit(nothing)
    mixed, r1 = fit(0.25)
    cloned, r2 = fit(0.0)
    # With a detached coefficient the interior stationary point satisfies
    # 2*(u-0.5)*(0.5+u) = alpha, at state s=1.
    @assert plain > 0.9
    @assert abs(mixed - sqrt(0.25+0.25/2)) < 1e-3
    @assert abs(cloned - 0.5) < 1e-3
    @assert r0 < r1 < r2
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && OfflineTD3.run()
