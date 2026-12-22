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

function sampling_allocations(n, batch_size)
    allocating = build(IndexedReplayBuffer,n)
    reused = deepcopy(allocating)
    samples = Vector{Int}(undef,batch_size)
    slots = Vector{Int}(undef,batch_size)
    weights = Vector{Float32}(undef,batch_size)
    # Warm both implementations and check the same random stream and output.
    for _ in 1:10
        expected = sample_batch(allocating,batch_size)
        actual = sample_batch!(samples,slots,weights,reused)
        @assert actual == expected
    end
    @assert rand(copy(allocating.rng)) == rand(copy(reused.rng))
    allocating_bytes = @allocated sample_batch(allocating,batch_size)
    reused_bytes = @allocated sample_batch!(samples,slots,weights,reused)
    println("N=$n B=$batch_size sampling-only allocated bytes: allocating=",
            allocating_bytes, " reused=", reused_bytes)
end

println("Julia ", VERSION, ", threads=", Threads.nthreads(), ", seeds 55 and 2026")
for n in (1_000, 10_000, 100_000)
    benchmark(n,64,50)
    sampling_allocations(n,64)
end
