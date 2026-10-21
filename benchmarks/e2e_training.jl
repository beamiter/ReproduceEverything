# Compare the same residual-training loss/gradient with frozen attention
# recomputed vs cached. Run: julia --project=e2e benchmarks/e2e_training.jl
using Flux, Random, Statistics, TOML, LinearAlgebra
include("../e2e/e2e_final.jl")
using .JuliaFunE2E
Random.seed!(20261021)
policy = OfflineDrivingPolicy(;rng=MersenneTwister(20261021))
Flux.testmode!(policy)
data = offline_training_data(policy,synthetic_offline_scenarios(split=:train,seed=20261021))
ctx, target = data.context, data.labels
features = JuliaFunE2E._tracking_features(ctx)
fixed = policy.actions(ctx) .- reshape(policy.actions.context_skip(features),size(target))
weight = reshape(Float32[8,1],2,1,1)
full() = Flux.withgradient(policy.actions) do dec
    mean(abs2,weight .* (dec(ctx) .- target))
end
cached() = Flux.withgradient(policy.actions.context_skip) do residual
    mean(abs2,weight .* (fixed .+ reshape(residual(features),size(target)) .- target))
end
a,b=full(),cached() # warm-up both implementations
@assert isapprox(a[1],b[1])
@assert isapprox(a[2][1].context_skip.weight,b[2][1].weight)
@assert isapprox(a[2][1].context_skip.bias,b[2][1].bias)
function measure(f)
    samples = [@timed f() for _ in 1:7]
    return Dict("median_seconds"=>median(s.time for s in samples),
                "median_bytes"=>median(s.bytes for s in samples))
end
report = Dict("julia"=>string(VERSION),"flux"=>string(pkgversion(Flux)),
    "cpu"=>Sys.CPU_NAME,"julia_threads"=>Threads.nthreads(),"blas_threads"=>BLAS.get_num_threads(),
    "samples"=>length(data.observations),"trials"=>7,"warmup"=>true,
    "loss"=>Float64(a[1]),"equivalent_residual_gradient"=>true,
    "full_attention_gradient"=>measure(full),"cached_residual_gradient"=>measure(cached),
    "scope"=>"CPU training step only; excludes one-time context/attention cache; no driving inference speed claim")
TOML.print(stdout,report;sorted=true)
