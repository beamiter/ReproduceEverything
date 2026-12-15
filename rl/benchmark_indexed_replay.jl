# Run from the repository root with julia --project=rl rl/benchmark_indexed_replay.jl
using Random, Statistics
include("rl_final.jl")
using .JuliaFunRL

function build(kind, n)
    b = kind{Int}(n; rng=MersenneTwister(55))
    for i in 1:n
        push!(b,i; priority=1 + mod(i,31))
    end
    return b
end

function cycle!(buffer, errors)
    push!(buffer,0)
    batch, indices, weights = sample_batch(buffer,length(errors))
    update_priorities!(buffer,indices,errors)
    return batch, indices, weights
end

function measure!(buffer, errors)
    times = [@elapsed cycle!(buffer,row) for row in eachrow(errors)]
    bytes = @allocated cycle!(buffer,view(errors,1,:))
    return (; median_us=round(1e6*median(times); digits=2), bytes)
end

function benchmark(n, batch_size, repeats)
    cdf = build(PrioritizedReplayBuffer,n)
    indexed = build(IndexedReplayBuffer,n)
    errors = randn(MersenneTwister(2026), repeats, batch_size)
    for row in eachrow(errors)
        items, indices, weights = cycle!(cdf,row)
        b, i, w = cycle!(indexed,row)
        @assert items == b && indices == i && weights ≈ w
    end
    measure!(cdf,errors)
    measure!(indexed,errors)
    println("N=$n B=$batch_size cycles=$repeats CDF=",measure!(cdf,errors),
            " indexed=",measure!(indexed,errors))
end

println("Julia ", VERSION, ", threads=", Threads.nthreads(), ", seeds 55 and 2026")
for n in (1_000, 10_000, 100_000)
    benchmark(n,64,50)
end
