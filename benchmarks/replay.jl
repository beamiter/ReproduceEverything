# Bounded CPU replay-sampling comparison; no training or saved data required.
# Run: julia --startup-file=no --project=rl benchmarks/replay.jl
# Quick path/semantics check: append --smoke (smaller workload, one measurement).
# The references separate the scalar closure-boxing fix from CDF reuse so that
# their contributions are not conflated. Results are local timing observations.
using Random, Statistics
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

# Exact pre-round implementation, retained only as a benchmark reference.
function boxed_categorical(rng, probabilities)
    isempty(probabilities) && throw(ArgumentError("empty"))
    all(value -> isfinite(value) && value >= 0, probabilities) || throw(ArgumentError("invalid"))
    scale = maximum(probabilities)
    scale > 0 || throw(ArgumentError("zero mass"))
    T = promote_type(Float64, typeof(float(scale)))
    scale = T(scale)
    total = sum(value -> T(value) / scale, probabilities)
    threshold = rand(rng) * total
    cumulative = zero(T)
    last_positive = firstindex(probabilities)
    for index in eachindex(probabilities)
        weight = T(probabilities[index]) / scale
        weight > 0 && (last_positive = index)
        cumulative += weight
        threshold < cumulative && return index
    end
    return last_positive
end
function previous_sample(buffer, batch_size, choose::F; beta=0.4f0) where {F}
    scaled = buffer.priorities .^ buffer.alpha
    probabilities = scaled ./ sum(scaled)
    indices = [choose(buffer.rng, probabilities) for _ in 1:batch_size]
    weights = (length(buffer) .* probabilities[indices]) .^ (-beta)
    weights ./= maximum(weights)
    return buffer.storage[indices], indices, Float32.(weights)
end
old_boxed(buffer, batch_size) = previous_sample(buffer, batch_size, boxed_categorical)
old_unboxed(buffer, batch_size) = previous_sample(buffer, batch_size, sample_categorical)

all(==("--smoke"), ARGS) || throw(ArgumentError("only --smoke is supported"))
const SMOKE = "--smoke" in ARGS
const N = SMOKE ? 1_000 : 10_000
const B = SMOKE ? 16 : 128
const SEED = 42
const WARMUPS = SMOKE ? 1 : 3
const REPEATS = SMOKE ? 1 : 20
buffer = PrioritizedReplayBuffer{Int}(N; rng=MersenneTwister(SEED))
for i in 1:N
    push!(buffer, i; priority=1+(i%10))
end
boxed_check = old_boxed(deepcopy(buffer), B)
unboxed_check = old_unboxed(deepcopy(buffer), B)
cdf_check = sample_batch(deepcopy(buffer), B)
@assert boxed_check[2] == unboxed_check[2] == cdf_check[2]
@assert isapprox(boxed_check[3], cdf_check[3]; rtol=1e-6)
println("Julia=",VERSION," threads=",Threads.nthreads()," N=",N," batch=",B," seed=",SEED,
        " warmups=",WARMUPS," repeats=",REPEATS," statistic=median priorities=1:10+epsilon alpha=0.6 beta=0.4")
println("fixed_seed_indices_equal=true normalized_weights_match_rtol=1e-6")
for (name, run) in (("previous_boxed",old_boxed), ("previous_unboxed",old_unboxed), ("current_cdf",sample_batch))
    local work = deepcopy(buffer)
    for _ in 1:WARMUPS
        run(work, B)
    end
    local timings = [@elapsed run(work, B) for _ in 1:REPEATS]
    local bytes = @allocated run(work, B)
    println(name," median_ms=",1000median(timings)," allocated_bytes=",bytes)
end
