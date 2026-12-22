using Test, Random
using .JuliaFunRL

# A flat, high-precision oracle. Build all unnormalised masses directly
# from raw priorities without using any of the tree's derived quantities.
function replay_reference(rng, priorities, alpha, beta, count)
    masses = BigFloat.(priorities) .^ BigFloat(alpha)
    cdf = cumsum(masses)
    indices = [findfirst(>(rand(rng) * last(cdf)), cdf) for _ in 1:count]
    raw = masses[indices] .^ (-BigFloat(Float32(beta)))
    return indices, Float32.(raw ./ maximum(raw))
end

@testset "Indexed replay against a flat CDF over repeated wraparound" begin
    for alpha in (0f0, 0.6f0, 1f0, 4f0)
        changes = MersenneTwister(511)
        draws = MersenneTwister(901)
        b = IndexedReplayBuffer{Int}(19; alpha, rng=copy(draws))
        p = Float32[]
        items = Int[]
        for t in 1:80
            if t % 3 == 1
                push!(b,t)
                priority = isempty(p) ? 1f0 : maximum(p)
            else
                raw = exp2(12rand(changes)-6)
                push!(b,t; priority=raw)
                priority = Float32(raw+b.epsilon)
            end
            slot = mod1(t,19)
            if t <= 19
                push!(p,priority)
                push!(items,t)
            else
                p[slot] = priority
                items[slot] = t
            end
            if t % 2 == 0
                indices = rand(changes, eachindex(p), 5)
                errors = randn(changes,5)
                update_priorities!(b, indices, errors)
                for (i,e) in zip(indices,errors)
                    p[i] = Float32(abs(e)+b.epsilon)
                end
            end
            count, beta = min(t,8), rand(changes, (0.,0.4,1.))
            refs, weights = replay_reference(draws, p, alpha, beta, count)
            samples, slots, actual = sample_batch(b,count; beta)
            @test slots == refs && samples == items[refs]
            @test actual == weights
        end
        @test rand(draws) == rand(b.rng)
    end
end

mutable struct ReplayQuantileRNG <: AbstractRNG
    u::Float64
end
Random.rand(rng::ReplayQuantileRNG) = rng.u

@testset "Indexed replay at boundaries and extreme scales" begin
    rng = ReplayQuantileRNG(0.)
    b = IndexedReplayBuffer{Int}(7; rng, alpha=1, epsilon=1f-40)
    for i in 1:7
        push!(b,i; priority=i==3 ? 2 : 1)
    end
    # The last leaf in the underlying power-of-two tree is empty.
    for (k,slot) in enumerate([1,2,3,3,4,5,6,7])
        rng.u = (k-1)/8
        @test only(sample_batch(b,1)[2]) == slot
    end
    rng.u = prevfloat(1.)
    @test only(sample_batch(b,1)[2]) == 7

    # Direct powers overflow on the dominant leaf, underflow on the others.
    # Removing it must instantly restore the previous distribution.
    high = IndexedReplayBuffer{Int}(3; rng, alpha=20, epsilon=1f-40)
    for i in 1:3
        push!(high,i; priority=1f-30)
    end
    update_priorities!(high,[2],[1f30])
    for r in (0.,.1,.5,.75,prevfloat(1.))
        rng.u = r
        @test only(sample_batch(high,1)[2]) == 2
    end
    update_priorities!(high,[2],[1f-30])
    for k in 1:3
        rng.u = (k-.5)/3
        @test only(sample_batch(high,1)[2]) == k
    end
    # alpha zero remains uniform even when the priority ratio is tiny.
    equal = IndexedReplayBuffer{Int}(2; rng, alpha=0, epsilon=1f-40)
    push!(equal,1; priority=0)
    push!(equal,2; priority=floatmax(Float32))
    rng.u = 0.5
    @test sample_batch(equal,2; beta=1) == ([2,2],[2,2],ones(Float32,2))
end

@testset "Indexed replay validation and atomic updates" begin
    @test_throws ArgumentError IndexedReplayBuffer{Int}(0)
    @test_throws ArgumentError IndexedReplayBuffer{Int}(1; alpha=1e100)
    @test_throws ArgumentError IndexedReplayBuffer{Int}(1; epsilon=1e-100)
    one = IndexedReplayBuffer{Int}(1)
    @test isempty(one)
    prefill!(one,1:3)
    @test sample_batch(one,1) == ([3],[1],[1f0])

    b = IndexedReplayBuffer{Int}(3; rng=MersenneTwister(55))
    prefill!(b,[1,2,3])
    original = deepcopy(b)
    @test_throws ArgumentError sample_batch(b,2; beta=Inf)
    @test_throws ArgumentError sample_batch(b,true)
    @test_throws ArgumentError sample_batch(b,4)
    @test_throws ArgumentError push!(b,4; priority=NaN)
    @test_throws DimensionMismatch update_priorities!(b,[1,3],[0.])
    @test_throws ArgumentError update_priorities!(b,[2,3],[5.,Inf])
    @test_throws ArgumentError update_priorities!(b,Any[2,true],[5.,1.])
    @test_throws BoundsError update_priorities!(b,[1,4],[8.,1.])
    @test_throws ArgumentError update_priorities!(b,[1,2],[8.,1e100])
    @test b.tree == original.tree && b.storage == original.storage && b.next_index == original.next_index
    @test sample_batch(b,3) == sample_batch(original,3)
    update_priorities!(b,[2,2],[1.,-10.])
    update_priorities!(original,[2],[10.])
    @test b.tree == original.tree
end

@testset "Reusable indexed replay outputs" begin
    for alpha in (0., .6, 20.), beta in (0., .4, 1.)
        b = IndexedReplayBuffer{Int}(20; alpha, rng=MersenneTwister(42))
        for i in 1:27
            push!(b,i; priority=exp2(i-14))
        end
        other = deepcopy(b)
        samples, slots, weights = zeros(Int,8), zeros(Int,8), zeros(Float32,8)
        for k in 1:10
            expected = sample_batch(other,8; beta)
            actual = sample_batch!(samples,slots,weights,b; beta)
            @test actual == expected
            @test actual[1] === samples && actual[2] === slots && actual[3] === weights
            update_priorities!(b,slots,ones(8))
            update_priorities!(other,slots,ones(8))
        end
        @test rand(b.rng) == rand(other.rng)
    end
    b = IndexedReplayBuffer{Int}(3; rng=MersenneTwister(21))
    prefill!(b,1:3)
    original = deepcopy(b)
    samples, slots, weights = fill(9,2), fill(8,2), fill(7f0,2)
    @test_throws DimensionMismatch sample_batch!(samples,[1],weights,b)
    @test_throws ArgumentError sample_batch!(samples,slots,weights,b; beta=NaN)
    @test_throws ArgumentError sample_batch!(samples,samples,weights,b)
    @test_throws ArgumentError sample_batch!(b.storage,zeros(Int,3),zeros(Float32,3),b)
    @test samples == [9,9] && slots == [8,8] && weights == [7f0,7f0]
    @test b.storage == original.storage
    @test rand(b.rng) == rand(original.rng)
end
