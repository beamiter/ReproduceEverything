using Test, Random, Flux

@testset "Rainbow Double selection, n-step projection and terminal omission" begin
    support = [-1., 0., 1.]
    x = Float32[1, 0]
    data = [Transition(x, 1, 0, Float32[0, 1], false; n_steps=2),
            Transition(x, 2, 0.5, fill(NaN32, 2), true)]
    function logits(inputs, probabilities)
        @test inputs == reshape(Float32[0, 1], 2, 1)
        return reshape(log.(probabilities), 3, 2, 1)
    end
    online(s) = logits(s, [0.7 0.1; 0.2 0.2; 0.1 0.7])
    target(s) = logits(s, [0.01 0.5; 0.09 0.25; 0.9 0.25])
    # Online selects action 2, though the target's own greedy choice is 1.
    projected = rainbow_targets(online, target, data, support; discount=0.5)
    @test projected ≈ [0.125 0; 0.8125 0.5; 0.0625 0.5]
    tied(s) = zeros(3, 2, 1)
    @test rainbow_targets(tied, target, data, support; discount=1)[:, 1] ≈ [0.01, 0.09, 0.9]
    unused(_) = error("should not evaluate a masked successor")
    @test rainbow_targets(unused, unused, data[2:2], support) == projected[:, 2:2]
    @test rainbow_targets(unused, unused, data, support; discount=0) == [0 0; 1 0.5; 0 0.5]
    @test_throws ArgumentError rainbow_targets(online, target, data, support; discount=-0.1)
    @test_throws ArgumentError rainbow_targets(online, target, data[2:2], [0., 1., 3.])
    @test_throws DimensionMismatch rainbow_targets(online, _ -> zeros(3, 3, 1), data, support)
    @test_throws DimensionMismatch rainbow_targets(_ -> zeros(2, 2), target, data, support)
    @test_throws ArgumentError rainbow_targets(_ -> fill(NaN, 3, 2, 1), target, data, support)
    data[1].next_state[1] = NaN32
    @test_throws ArgumentError rainbow_targets(online, target, data, support)
end

function rainbow_samples()
    accumulator = NStepAccumulator{Vector{Float32}}(2, 0.5)
    x, y = Float32[1, 0], Float32[0, 1]
    data = push!(accumulator, Transition(x, 1, 0.1, y, false))
    append!(data, push!(accumulator, Transition(y, 2, -0.2, x, false)))
    append!(data, push!(accumulator, Transition(x, 2, 1, fill(NaN32, 2), true)))
    return data
end

@testset "Rainbow one noise draw per network, weighted CE and unweighted KL" begin
    data = rainbow_samples()
    support = Float32[-1, 0, 1]
    weights = [1., 0., 3.]
    network(seed) = RainbowNetwork(2, 2, 3; hidden_dim=5, rng=MersenneTwister(seed))
    online, target = network(152), network(153)
    opt = Flux.setup(Descent(0.03f0), online)
    rng = MersenneTwister(154)
    reference_rng = copy(rng)
    a, b = deepcopy(online), deepcopy(target)
    reset_noise!(a; rng=reference_rng)
    reset_noise!(b; rng=reference_rng)
    projected = rainbow_targets(a, b, data, support; discount=0.5)
    logits = a(stack(t.state for t in data))
    expected_ce, expected_kl = Float64[], Float64[]
    for (i, t) in enumerate(data)
        p = softmax(Float64.(logits[:, t.action, i]))
        y = projected[:, i]
        push!(expected_ce, -sum(y .* log.(p)))
        push!(expected_kl, sum(y[j] * log(y[j] / p[j]) for j in eachindex(y) if y[j] > 0))
    end
    result = rainbow_update!(online, target, opt, data, support; discount=0.5, weights, rng)
    @test result.loss ≈ sum(weights .* expected_ce) / sum(weights)
    @test result.priorities ≈ expected_kl atol=1e-12
    @test all(>=(0), result.priorities)
    @test rand(rng) == rand(reference_rng)
    @test online.value[1].weight_epsilon == a.value[1].weight_epsilon
    @test target.advantage[2].bias_epsilon == b.advantage[2].bias_epsilon
    @test Flux.trainables(online) != Flux.trainables(a)
    @test Flux.trainables(target) == Flux.trainables(b)

    saved = copy.(Flux.trainables(online))
    for bad in ([0, 0, 0], [1, -1, 1], [1, 1, Inf])
        @test_throws ArgumentError rainbow_update!(online, target, opt, data, support; weights=bad, rng)
    end
    @test_throws DimensionMismatch rainbow_update!(online, target, opt, data, support; weights=[1], rng)
    @test_throws ArgumentError rainbow_update!(online, online, opt, data, support; rng)
    @test Flux.trainables(online) == saved

    buffer = IndexedReplayBuffer{eltype(data)}(6; rng=MersenneTwister(155))
    for (i, t) in enumerate(repeat(data, 2))
        push!(buffer, t; priority=i)
    end
    @test_throws ArgumentError rainbow_replay_update!(online, target, opt, buffer, 7, support; rng)
    # Compare the wrapper against explicit PER sampling and a direct update.
    shadow = deepcopy(buffer)
    samples, slots, weights = sample_batch(shadow, 6; beta=0.7)
    @test minimum(weights) < maximum(weights)
    clone, frozen, state = deepcopy((online, target, opt))
    direct = rainbow_update!(clone, frozen, state, samples, support; discount=0.5, weights, rng=copy(rng))
    update_priorities!(shadow, slots, direct.priorities)
    replay = rainbow_replay_update!(online, target, opt, buffer, 6, support; discount=0.5, beta=0.7, rng)
    @test replay.slots == slots && replay.weights == weights
    @test replay.loss == direct.loss && replay.priorities == direct.priorities
    @test Flux.trainables(online) == Flux.trainables(clone)
    @test buffer.tree == shadow.tree
end
