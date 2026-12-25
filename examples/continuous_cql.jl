# julia -O0 --startup-file=no --project=rl examples/continuous_cql.jl
module ContinuousCQL
using Flux, Random, LinearAlgebra
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

# One state, reward 1-a². Only ±0.5 are observed. For any slope θ,
# Qθ(a)=0.75+θ(a²-0.25) fits every record, even with the wrong sign.
feature(x) = x[2:2,:].^2 .- 0.25f0
offset(z) = z .+ 0.75f0
critic() = Chain(feature, Dense(ones(Float32,1,1),false), offset)

# At temperature 1, the exact penalty derivative is the mean of a²
# under density proportional to exp(θa²), minus 0.25. Integrate by
# midpoint quadrature and find the unique zero by bisection.
function reference_slope()
    a2 = (((1:4096) .- 0.5) ./ 4096).^2
    lo, hi = -4., 0.
    for _ in 1:50
        theta = (lo + hi) / 2
        w = exp.(theta .* a2)
        if dot(w,a2) > 0.25 * sum(w)
            hi = theta
        else
            lo = theta
        end
    end
    return (lo + hi) / 2
end

function fit(weight, data)
    actor = Dense(reshape(Float32[0.6,-1.5],2,1),false)
    agent = SACAgent(actor,critic(),critic();alpha=0.1,actor_lr=0.02,critic_lr=0.04)
    rng = MersenneTwister(8137)
    for i in 1:300
        i == 201 && Flux.adjust!(agent.critic_opt,0.005f0)
        stats = continuous_cql_update!(agent,data...;weight,samples=32,rng)
        @assert stats.td1_loss == stats.td2_loss == 0
    end
    action = only(sac_action(agent,ones(Float32,1,1);deterministic=true))
    theta = only(agent.critics[1][2].weight)
    reward = 1-action^2
    println(iszero(weight) ? "SAC" : "CQL", " theta=", theta, " action=", action,
            " reward=", reward, " logged_TD_MSE=0")
    return (;theta,action,reward)
end

function run()
    BLAS.set_num_threads(1)
    data = (ones(Float32,1,32),repeat(Float32[-0.5 0.5],1,16),fill(0.75f0,32),
            fill(NaN32,1,32),trues(32))
    reference = reference_slope()
    println("records=32 updates=300 samples_per_source=32 seed=8137 reference_theta=",reference)
    sac = fit(0,data)
    cql = fit(1,data)
    @assert sac.theta == 1 && abs(sac.action) > 0.85
    @assert abs(cql.theta-reference) < 0.15
    @assert cql.reward > 0.95 && sac.reward < 0.3
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && ContinuousCQL.run()
