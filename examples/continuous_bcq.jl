# julia -O0 --startup-file=no --project=rl examples/continuous_bcq.jl
module ContinuousBCQStudy
using Flux, Random, Statistics, LinearAlgebra
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

# Reward is s*a, with s = ±1. At each state the log contains a weak
# (0.25*s) and a strong (0.65*s) response, both with equal frequency.
interaction(x) = x[1:1,:] .* x[2:2,:]
critic() = Chain(interaction,Dense(zeros(Float32,1,1),false))

function train()
    x = repeat(Float32[-1 -1 1 1],1,16)
    a = repeat(Float32[-0.25 -0.65 0.25 0.65],1,16)
    data = (x,a,vec(x .* a),fill(NaN32,size(x)),trues(size(x,2)))
    encoder = Dense(Float32[0 1; 0 0],Float32[0,-1])
    decoder = Dense(Float32[0.1 0.25],false)
    actor = Dense(zeros(Float32,1,2),false)
    agent = ContinuousBCQAgent(encoder,decoder,actor,critic(),critic();
        latent_dim=1,phi=0.07,kl_weight=0.005,vae_lr=0.02,actor_lr=0.02,critic_lr=0.02)
    rng = MersenneTwister(4191)
    for i in 1:400
        i == 301 && Flux.adjust!(agent.opt.vae,0.003f0)
        stats = continuous_bcq_update!(agent,data...;rng)
        @assert isfinite(stats.vae_loss) && isfinite(stats.actor_loss)
    end
    q_error = maximum(maximum(abs,vec(q(vcat(x,a))) .- data[3]) for q in agent.critics)
    return agent,q_error
end

function run()
    BLAS.set_num_threads(1)
    agent,q_error = train()
    # Use the same draws in each ablation. Evaluate the known reward
    # directly. The first candidate estimates a one-sample policy.
    states = repeat(Float32[-1 1],1,256)
    pool = continuous_bcq_candidates(agent,states;samples=16,rng=MersenneTwister(4192))
    signs = vec(states)
    base = dropdims(pool.base;dims=1) .* signs'
    perturbed = dropdims(pool.actions;dims=1) .* signs'
    single = mean(base[1,:])
    single_shifted = mean(perturbed[1,:])
    best_base = mean(maximum(base;dims=1))
    selected = mean(states .* pool.selected)
    largest_shift = maximum(abs,pool.actions .- pool.base)
    println("records=64 updates=400 train_seed=4191 eval_seed=4192 states=512 candidates=16")
    println("reward_one=",single," reward_one_perturbed=",single_shifted,
            " reward_best_base=",best_base," reward_BCQ=",selected)
    println("max_perturbation=",largest_shift," logged_Q_max_error=",q_error)
    @assert q_error < 1e-3 && largest_shift <= agent.phi + 1e-6
    @assert selected ≈ mean(maximum(perturbed;dims=1))
    @assert selected > single_shifted + 0.04 && selected > best_base + 0.04
    @assert 0.55 < selected < 0.85
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && ContinuousBCQStudy.run()
