# julia -O0 --startup-file=no --project=rl examples/continuous_ppo.jl [--smoke]
module ContinuousPPO
import Flux
using Random
using LinearAlgebra: BLAS
include("continuous_control.jl")
using .ContinuousControl.JuliaFunRL
const C = ContinuousControl

function fit(seed, rounds)
    rng = MersenneTwister(seed)
    # Begin with a zero deterministic action and a nonzero exploration scale.
    model = (actor=Flux.Dense(zeros(Float32,2,2),Float32[0,-0.7]),
             value=Flux.Dense(zeros(Float32,1,2),zeros(Float32,1)))
    opt = Flux.setup(Flux.Adam(0.012f0),model)
    measure() = C.evaluate(s -> continuous_ppo_sample(model,s;deterministic=true).actions)
    initial = measure()
    updates = 0
    for _ in 1:rounds
        # A fresh batch of 128 two-step episodes under the current policy.
        x = 2 .* rand(rng,Float32,128) .- 1
        s1 = C.state(x,-1)
        one = continuous_ppo_sample(model,s1;rng)
        u = vec(one.actions)
        y = C.next(x,u)
        s2 = C.state(y,1)
        two = continuous_ppo_sample(model,s2;rng)
        r2 = -C.cost(y,vec(two.actions))
        returns = vcat(-C.cost(x,u) .+ C.GAMMA .* r2,r2)
        old = vcat(one.values,two.values)
        adv = normalize_advantages(returns .- old)
        stats = continuous_ppo_update!(model,opt,hcat(s1,s2),hcat(one.pre_tanh,two.pre_tanh),
            vcat(one.logprobs,two.logprobs),old,returns,adv;
            epochs=3,batch_size=128,target_kl=0.03,rng)
        @assert stats.initial.approximate_kl < 1e-8
        updates += stats.updates
    end
    return (;seed,rounds,episodes=128*rounds,updates,initial,final=measure())
end

function run(args=ARGS)
    isempty(args) || args==["--smoke"] || error("only --smoke is supported")
    BLAS.set_num_threads(1)
    optimum = C.evaluate(C.optimal)
    println("Julia=",VERSION," Flux=",pkgversion(Flux)," optimal=",optimum)
    for seed in (isempty(args) ? (9840,9841,9842) : (9840,))
        result = fit(seed,48)
        println(result)
        flush(stdout)
        @assert optimum-1f-6 <= result.final < result.initial
    end
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && ContinuousPPO.run()
