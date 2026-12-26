using Test, Random
using .JuliaFunRL

# Independent copies of the original allocating operations catch changes in
# RNG use, pairwise summation order and Float32 batch normalization.
function allocating_cdf_reference(rng, b, count, beta)
    logs = log.(Float64.(b.priorities))
    scaled = Float64(b.alpha) .* (logs .- maximum(logs))
    masses = exp.(scaled)
    cdf = cumsum(masses)
    tail = findlast(>(0), masses)
    slots = [min(searchsortedlast(cdf, rand(rng)*last(cdf))+1, tail) for _ in 1:count]
    logweights = -Float64(Float32(beta)) .* scaled[slots]
    weights = Float32.(exp.(logweights .- maximum(logweights)))
    return (b.storage[slots], slots, weights), cdf
end

@testset "Reusable uniform replay preserves draws across wraparound" begin
    for rng in (MersenneTwister(12), Xoshiro(12))
        b = ReplayBuffer{String}(19; rng=copy(rng))
        prefill!(b, string.(1:19))
        other = deepcopy(b)
        samples, slots = fill("", 9), zeros(Int, 9)
        for i in 20:42
            push!(b, string(i))
            push!(other, string(i))
            expected = rand(rng, eachindex(b.storage), length(samples))
            @test sample_batch!(samples, slots, b) === (samples, slots)
            @test slots == expected
            @test samples == b.storage[expected] == sample_batch(other, 9)
        end
        @test rand(b.rng) == rand(rng) == rand(other.rng)
    end
end

@testset "Reusable CDF matches the allocating reference after updates" begin
    for alpha in (0, 0.6, 5, floatmax(Float32))
        rng = MersenneTwister(989)
        b = PrioritizedReplayBuffer{Int}(257; rng=copy(rng), alpha, epsilon=1f-40)
        samples, slots, weights = zeros(Int, 17), zeros(Int, 17), zeros(Float32, 17)
        cdf = fill(-1.0, b.capacity)
        for i in 1:300
            push!(b, i; priority=exp2(mod(i, 241)-120))
            i in (31, 128, 129, 200, 257, 300) || continue
            for beta in (0, 0.4, 1)
                expected, cumulative = allocating_cdf_reference(rng, b, 17, beta)
                @test sample_batch(deepcopy(b), 17; beta) == expected
                actual = sample_batch!(samples, slots, weights, b; beta, cdf)
                @test actual === (samples, slots, weights)
                @test actual == expected
                @test cdf[1:length(b)] == cumulative
                @test all(==(-1.0), cdf[length(b)+1:end])
                update_priorities!(b, slots, 1:17)
            end
        end
        @test rand(b.rng) == rand(rng)
    end
end

@testset "Invalid replay outputs leave storage, scratch and RNG intact" begin
    u = prefill!(ReplayBuffer{Int}(3; rng=MersenneTwister(5)), 1:3)
    @test_throws ArgumentError sample_batch!(Int[], Int[], u)
    @test_throws ArgumentError sample_batch!(zeros(Int, 4), zeros(Int, 4), u)
    @test_throws ArgumentError sample_batch!(u.storage, zeros(Int, 3), u)
    @test_throws ArgumentError sample_batch!(zeros(Int, 3), u.storage, u)
    slots = fill(-1, 3)
    @test_throws ArgumentError sample_batch!(slots, slots, u)
    @test_throws DimensionMismatch sample_batch!(slots, [0], u)
    @test u.storage == [1,2,3] && rand(u.rng) == rand(MersenneTwister(5))

    b = prefill!(PrioritizedReplayBuffer{Float64}(3; rng=MersenneTwister(6)), [4.,5.,6.])
    samples, weights, cdf = fill(-2.0, 3), fill(-3f0, 3), fill(-4.0, 3)
    @test_throws ArgumentError sample_batch!(samples, slots, weights, b; cdf=b.storage)
    @test_throws ArgumentError sample_batch!(samples, slots, weights, b; cdf=samples)
    @test_throws ArgumentError sample_batch!(samples, slots, b.priorities, b; cdf)
    @test_throws ArgumentError sample_batch!(samples, slots, weights, b; cdf, beta=Inf)
    @test_throws DimensionMismatch sample_batch!(samples, slots, weights, b; cdf=[0.0])
    @test_throws DimensionMismatch sample_batch!(samples, slots, Float32[], b; cdf)
    @test b.storage == [4.,5.,6.] && b.priorities == ones(3)
    b.priorities[2] = NaN32
    @test_throws ArgumentError sample_batch!(samples, slots, weights, b; cdf)
    pop!(b.priorities)
    @test_throws DimensionMismatch sample_batch!(samples, slots, weights, b; cdf)
    @test samples == fill(-2.0, 3) && slots == fill(-1, 3) && weights == fill(-3f0, 3)
    @test cdf == fill(-4.0, 3) && rand(b.rng) == rand(MersenneTwister(6))
end
