# julia -O0 --startup-file=no --project=rl examples/continuous_offline.jl
module ContinuousOffline
using Flux, Random, Statistics, LinearAlgebra
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

# One-step task with reward s*a. At each state the log contains three
# wrong-way actions for every right-way action, all of magnitude 0.5.
function dataset()
    s = Float32[-1 -1 -1 -1 1 1 1 1]
    r = Float32[-0.5, -0.5, -0.5, 0.5, -0.5, -0.5, -0.5, 0.5]
    actions = s .* reshape(r,1,:)
    return (s, actions, r, fill(NaN32,size(s)), trues(8))
end

interaction(x) = x[1:1,:] .* x[2:2,:]
critic() = Chain(interaction, Dense(zeros(Float32,1,1),false))

function fit(method, data)
    actor = Dense(zeros(Float32,2,1),zeros(Float32,2))
    critics = (q1=critic(), q2=critic())
    target = deepcopy(critics)
    models = method == :awac ? (;critics...,actor) :
             (;critics...,actor,value=Dense(zeros(Float32,1,1),zeros(Float32,1)))
    opt = Flux.setup(Adam(0.04f0),models)
    rng = MersenneTwister(7301)
    for i in 1:300
        i == 201 && Flux.adjust!(opt,0.003f0)
        stats = if method == :awac
            continuous_awac_update!(models,target,opt,data...; tau=0.25,lambda=0.5,samples=32,rng)
        else
            continuous_iql_update!(models,target,opt,data...; tau=0.25,expectile=0.9,
                                   beta=(method == :bc ? 0 : 2))
        end
        @assert isfinite(stats.loss)
    end

    # The reference uses a common state baseline and inactive weight cap.
    # AWAC estimates that baseline independently per record, adding noise.
    # A weighted normal MLE matches the mean and variance in latent space.
    p = method == :bc ? 0.25 : 1 / (1 + 3exp(-2))
    u = atanh(0.5)
    reference = tanh((2p-1)*u)
    reference_std = 2u*sqrt(p*(1-p))
    s = Float32[-1 1]
    actions = continuous_offline_action(models,s)
    sigma = exp.(models.actor(s)[2,:])
    reward = mean(s .* actions)
    x = vcat(data[1], data[2])
    q_error = maximum(maximum(abs, vec(q(x)) .- data[3]) for q in critics)
    println(method, " mean_reward=", reward, " reference=", reference,
            " latent_std=", mean(sigma), " reference_std=", reference_std,
            " Q_error=", q_error)
    # For IQL the 0.9-expectile satisfies 0.9*(0.5-V) = 3*0.1*(V+0.5).
    if method != :awac
        @assert maximum(abs,models.value(s) .- 0.25) < 0.001
    end
    tolerance = method == :awac ? 0.02 : 0.001
    @assert maximum(abs, actions .* s .- reference) < tolerance
    @assert maximum(abs, sigma .- reference_std) < tolerance
    @assert q_error < 0.001
    return reward
end

function run()
    BLAS.set_num_threads(1)
    data = dataset()
    println("records=8 updates=300 AWAC_samples=32 seed=7301")
    bc, iql, awac = map(method -> fit(method,data), (:bc,:iql,:awac))
    @assert bc < 0 < min(iql,awac)
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && ContinuousOffline.run()
