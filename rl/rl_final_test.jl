using Test
using Flux
using LinearAlgebra
using Random

include("rl_final.jl")
using .JuliaFunRL

const TEST_RNG = MersenneTwister(20260822)

@testset "terminal targets ignore unavailable bootstrap values" begin
    for unused in (NaN, Inf, -Inf, 1e100)
        next_q = fill(unused, 2, 1)
        @test dqn_targets([1.0], [true], next_q) == [1.0]
        @test dqn_targets([1.0], Float32[1], next_q;
                          online_next_values=next_q) == [1.0]
        @test discounted_returns([1.0]; terminated=[true], bootstrap=unused) == Float32[1]
        advantages, returns = generalized_advantages([1.0], [0.0], [unused], [true];
                                                      normalize=false)
        @test advantages == Float32[1]
        @test returns == Float32[1]
    end
    @test dqn_targets([1.0], [false], fill(NaN, 2, 1); discount=0) == [1.0]
    for invalid in (NaN, Inf, -Inf)
        @test_throws ArgumentError dqn_targets([0.0], [false], reshape([1.0, 100.0], 2, 1);
                                               online_next_values=reshape([invalid, 1.0], 2, 1),
                                               discount=1)
    end
    @test dqn_targets([1.0], [false], reshape([1.0, 100.0], 2, 1);
                      online_next_values=fill(NaN, 2, 1), discount=0) == [1.0]
    @test dqn_targets([0.0, 1.0], [false, true], [1.0 NaN; 100.0 NaN];
                      online_next_values=[1.0 NaN; 2.0 NaN], discount=1) == [100.0, 1.0]
    @test discounted_returns([1.0, 2.0]; discount=0, bootstrap=NaN) == Float32[1, 2]
    @test discounted_returns([1.0, 2.0]; discount=1, terminated=[true, false],
                             bootstrap=10) == Float32[1, 12]
    advantages, returns = generalized_advantages([1.0, 2.0], [0.0, 0.0], [4.0, NaN],
                                                  [false, true]; discount=0.5,
                                                  truncated=[true, false], normalize=false)
    @test advantages == Float32[3, 2]
    @test returns == Float32[3, 2]
    @test_throws ArgumentError dqn_targets([1.0], [false], fill(NaN, 2, 1))
    @test_throws ArgumentError discounted_returns([1.0]; bootstrap=1e100)
    @test_throws ArgumentError generalized_advantages([1.0], [0.0], [NaN], [false];
                                                      truncated=[true])
    @test_throws ArgumentError generalized_advantages([1.0], [0.0], [1e100], [false])
    @test_throws ArgumentError dqn_targets([1.0], [0.5], zeros(2, 1))
    @test_throws ArgumentError discounted_returns([1.0]; terminated=[NaN])
    @test_throws ArgumentError generalized_advantages([1.0], [0.0], [0.0], [false];
                                                      truncated=[0.5])
end

@testset "wide finite C51 support and reward projection" begin
    probabilities = reshape([0.2, 0.3, 0.5], 3, 1)
    for support in (Float32[-2e38, 0, 2e38], [-1e100, 0.0, 1e100],
                    [-floatmax(Float64), 0.0, floatmax(Float64)],
                    [0.0, nextfloat(0.0), 2nextfloat(0.0)])
        projected = c51_projection(probabilities, [0.0], [false], support; discount=1)
        @test projected ≈ probabilities atol=1e-14
        @test all(isfinite, projected)
        @test sum(projected) ≈ 1.0 atol=1e-14
    end
    for reward in (1e100, floatmax(Float64))
        @test vec(c51_projection(probabilities, [reward], [false], [-1, 0, 1])) == [0, 0, 1]
        @test vec(c51_projection(probabilities, [-reward], [true], [-1, 0, 1])) == [1, 0, 0]
    end
    @test eltype(c51_projection(Float32.(probabilities), [0.0], [true], [-1, 0, 1])) == Float32
    for support in ([-Inf, 0.0, Inf], [-1.0, NaN, 1.0])
        @test_throws ArgumentError c51_projection(probabilities, [0.0], [false], support)
    end
    @test_throws ArgumentError c51_projection(probabilities, [NaN], [true], [-1, 0, 1])
end

@testset "Float32 targets and DQN configuration reject conversion overflow" begin
    @test_throws ArgumentError JuliaFunRL.td_errors(zeros(Float32, 1, 1), [1], [1e100])
    @test_throws ArgumentError dqn_targets([1e100], [true], zeros(Float32, 1, 1))
    @test_throws ArgumentError discounted_returns([1e100])
    @test_throws ArgumentError generalized_advantages([1e100], [0.0], [0.0], [true])
    for delta in (1e-100, 1e100)
        @test_throws ArgumentError DQNConfig(huber_delta=delta)
    end
    @test DQNConfig(huber_delta=0.5).huber_delta == 0.5f0
end

struct FixedCategoricalRNG <: AbstractRNG
    value::Float64
end
Random.rand(rng::FixedCategoricalRNG) = rng.value

@testset "categorical sampling with overflowing finite weights" begin
    expected_rng = MersenneTwister(42)
    expected = [rand(expected_rng) < 0.5 ? 1 : 2 for _ in 1:64]
    @test 1 in expected && 2 in expected
    for weight in (floatmax(Float16), floatmax(Float32), floatmax(Float64), typemax(Int64))
        rng = MersenneTwister(42)
        weights = [weight, weight, zero(weight)]
        @test [sample_categorical(rng, weights) for _ in 1:64] == expected
    end
    rng = MersenneTwister(42)
    @test [sample_categorical(rng, [1.0, 1.0, 0.0]) for _ in 1:64] == expected
    @test_throws ArgumentError sample_categorical([Inf, 1.0])
    @test_throws ArgumentError sample_categorical([NaN, 1.0])
    @test sample_categorical(FixedCategoricalRNG(0.0), [0.0, 1.0, 0.0]) == 2
    @test sample_categorical(FixedCategoricalRNG(prevfloat(1.0)), [0.0, 1.0, 0.0]) == 2
    @test sample_categorical(FixedCategoricalRNG(0.5), [1.0, 0.0, 1.0, 0.0]) == 3
end

@testset "stable and transactional prioritized replay" begin
    for invalid in (1e100, Inf, NaN)
        @test_throws ArgumentError PrioritizedReplayBuffer{Int}(2; alpha=invalid)
        @test_throws ArgumentError PrioritizedReplayBuffer{Int}(2; epsilon=invalid)
    end
    @test_throws ArgumentError PrioritizedReplayBuffer{Int}(2; epsilon=1e-100)

    huge = PrioritizedReplayBuffer{Int}(2; alpha=2, rng=FixedCategoricalRNG(0.1))
    push!(huge, 1; priority=1f30)
    push!(huge, 2; priority=2f30)
    batch, indices, weights = sample_batch(huge, 2; beta=1)
    @test batch == indices == [1, 1]
    @test weights == ones(Float32, 2)

    tiny = PrioritizedReplayBuffer{Int}(2; alpha=1, epsilon=1f-44, rng=FixedCategoricalRNG(0))
    push!(tiny, 1; priority=1f-40)
    push!(tiny, 2; priority=1)
    batch, indices, weights = sample_batch(tiny, 2; beta=1)
    @test batch == indices == [1, 1]
    @test weights == ones(Float32, 2)

    # With alpha zero, priorities do not affect the uniform draw, even if
    # their untransformed sum would overflow or their ratio would underflow.
    uniform = PrioritizedReplayBuffer{Int}(2; alpha=0, epsilon=1f-44, rng=FixedCategoricalRNG(0.5))
    push!(uniform, 1; priority=1f-40)
    push!(uniform, 2; priority=floatmax(Float32))
    @test sample_batch(uniform, 2)[2] == [2, 2]

    buffer = PrioritizedReplayBuffer{Int}(2; rng=MersenneTwister(17))
    push!(buffer, 1; priority=2)
    push!(buffer, 2; priority=4)
    saved = copy(buffer.priorities)
    for (indices, errors, exception) in (([1, 3], [9.0, 8.0], BoundsError),
                                        ([1, 2], [9.0, NaN], ArgumentError),
                                        ([1, 2], [9.0, 1e100], ArgumentError))
        @test_throws exception update_priorities!(buffer, indices, errors)
        @test buffer.priorities == saved
    end
    for invalid in (1:2, :, [1, 2], true, 1.0, CartesianIndex(1))
        @test_throws ArgumentError update_priorities!(buffer, Any[1, invalid], [9.0, 8.0])
        @test buffer.priorities == saved
    end
    @test_throws BoundsError update_priorities!(buffer, [big(1), big(2)^100], [9.0, 8.0])
    @test buffer.priorities == saved
    @test_throws ArgumentError push!(buffer, 3; priority=1e100)
    @test buffer.storage == [1, 2]
    @test buffer.priorities == saved
    @test update_priorities!(buffer, [1, 1], [3.0, 5.0]) === buffer
    @test buffer.priorities[1] ≈ 5 + buffer.epsilon
    update_priorities!(buffer, [2], [typemin(Int64)])
    @test isfinite(buffer.priorities[2]) && buffer.priorities[2] > 0

    # Ordinary priorities still implement p_i ∝ priority_i^alpha and the
    # normalized importance ratio (p_min / p_i)^beta for the sampled batch.
    ordinary = PrioritizedReplayBuffer{Int}(8; alpha=0.6, rng=MersenneTwister(42))
    for i in 1:8
        push!(ordinary, i; priority=i)
    end
    reference_rng = MersenneTwister(42)
    p = Float64.(ordinary.priorities) .^ Float64(ordinary.alpha)
    p ./= sum(p)
    expected = [searchsortedlast(cumsum(p), rand(reference_rng)) + 1 for _ in 1:8]
    _, indices, weights = sample_batch(ordinary, 8; beta=0.7)
    reference_weights = (minimum(p[indices]) ./ p[indices]) .^ Float64(Float32(0.7))
    @test indices == expected
    @test weights ≈ Float32.(reference_weights)
    ordinary.alpha = Inf32
    @test_throws ArgumentError sample_batch(ordinary, 1)
    ordinary.alpha = 0.6f0
    ordinary.priorities[1] = NaN32
    @test_throws ArgumentError sample_batch(ordinary, 1)
end

@testset "ACER policy gradient treats truncated weights as constants" begin
    # Wang et al. (2017), as implemented in OpenAI baselines: only log π is
    # differentiated; ρ̄·(Q_ret − V) and [1 − c/ρ(a)]₊·π(a)·(Q(a) − V) are constants.
    function reference_gradient(logits, q_values, actions, behavior, returns, c)
        gradient = zeros(size(logits))
        for batch in axes(logits, 2)
            p = softmax(Float64.(logits[:, batch]))
            value = sum(p .* q_values[:, batch])
            score(a) = [Float64(i == a) for i in eachindex(p)] .- p  # ∇ log π(a)
            a = actions[batch]
            gradient[:, batch] .-= min(c, p[a] / behavior[a, batch]) *
                                   (returns[batch] - value) .* score(a)
            for j in eachindex(p)
                weight = max(0, 1 - c / (p[j] / behavior[j, batch]))
                gradient[:, batch] .-= weight * p[j] * (q_values[j, batch] - value) .* score(j)
            end
        end
        return gradient ./ size(logits, 2)
    end
    rng = MersenneTwister(3)
    logits = 2 .* randn(rng, 5, 4)
    q_values = randn(rng, 5, 4)
    behavior = softmax(randn(rng, 5, 4); dims = 1)
    actions = [1, 3, 5, 2]
    returns = randn(rng, 4) .+ 1
    for c in (10.0, 0.5)
        actor(candidate) = acer_loss(candidate, q_values, actions, behavior, returns;
                                     truncation = c, entropy_coefficient = 0,
                                     trust_coefficient = 0).actor_loss
        @test Flux.gradient(actor, logits)[1] ≈
              reference_gradient(logits, q_values, actions, behavior, returns, c) rtol = 1e-6
    end
    # Uniform four-action policy with a positive advantage for action 1: a
    # descent step must raise that logit (the old gradient lowered it).
    uniform_gradient = Flux.gradient(
        candidate -> acer_loss(candidate, zeros(4, 1), [1], fill(0.25, 4, 1), [1.0];
                               entropy_coefficient = 0).actor_loss,
        zeros(4, 1),
    )[1]
    @test uniform_gradient ≈ [-0.75, 0.25, 0.25, 0.25]
end

@testset "DDPG and Retrace targets mask terminal values and cut truncated traces" begin
    # A critic returns a (1, batch) matrix; targets stay one per transition.
    @test ddpg_targets(Float32[1, 2], Bool[false, true], Float32[3 4]; discount = 0.5) ==
          Float32[2.5, 2]
    for unused in (NaN, Inf, -Inf)
        @test ddpg_targets([1.0], [true], [unused]) == Float32[1]
        @test retrace_targets([1.0], [0.0], [unused], [1.0], [true]) == Float32[1]
    end
    # The successor of a terminal step starts a new episode and is not traced.
    @test retrace_targets([1.0, 2.0], [0.0, NaN], [NaN, 0.5], [1.0, 1.0], [true, false];
                          discount = 0.5) == Float32[1, 2.25]
    # Truncation still bootstraps from its next-state value but cuts the trace.
    rollout = (Float32[1, 1], Float32[0, 5], Float32[2, 0], Float32[1, 1], Bool[false, true])
    @test retrace_targets(rollout...; truncated = Bool[true, false], discount = 0.5,
                          lambda = 1) == Float32[2, 1]
    @test retrace_targets(rollout...; discount = 0.5, lambda = 1) == Float32[0, 1]
    @test_throws ArgumentError ddpg_targets([1.0], [false], [NaN])
    @test_throws ArgumentError ddpg_targets([1.0], [0.5], [1.0])
    @test_throws ArgumentError retrace_targets([1.0], [0.0], [NaN], [1.0], [false])
    @test_throws ArgumentError retrace_targets([1.0], [0.0], [0.0], [1.0], [0.5])
    @test_throws DimensionMismatch retrace_targets([1.0], [0.0], [0.0], [1.0], [false];
                                                   truncated = [true, false])
end

@testset "n-step accumulator flushes time-limit truncations" begin
    one_step(state, reward) = Transition(state, 1, reward, state + 1, false)
    accumulator = NStepAccumulator{Int}(3, 0.5)
    @test isempty(push!(accumulator, one_step(1, 1)))
    flushed = push!(accumulator, one_step(2, 2); truncated = true)
    @test [(t.state, t.next_state, t.reward, t.n_steps, t.terminated) for t in flushed] ==
          [(1, 3, 2.0f0, 2, false), (2, 3, 2.0f0, 1, false)]
    @test isempty(accumulator.queue)
    # The next episode starts a new window instead of extending the old one.
    @test isempty(push!(accumulator, one_step(10, 1)))
    @test isempty(push!(accumulator, one_step(11, 1)))
    emitted = only(push!(accumulator, one_step(12, 1)))
    @test (emitted.state, emitted.next_state, emitted.n_steps) == (10, 13, 3)
end

@testset "JuliaFunRL" begin
    @testset "environment and tabular control" begin
        environment = GridWorld(size = (2, 2), goal = (2, 2), trap = nothing)
        @test reset!(environment) == (1, 1)
        @test step!(environment, 1) == ((1, 1), -0.1f0, false)
        @test step!(environment, 2) == ((2, 1), -0.1f0, false)
        @test step!(environment, 4) == ((2, 2), 10.0f0, true)

        q_agent = TabularAgent(
            Tuple{Int,Int};
            learning_rate = 0.5,
            discount = 0.9,
            epsilon = 0,
            n_actions = 2,
            rng = copy(TEST_RNG),
        )
        q_values!(q_agent, (2, 1))[2] = 4
        @test q_learning_update!(q_agent, (1, 1), 1, 1, (2, 1), false) ≈ 4.6f0
        @test q_values!(q_agent, (1, 1))[1] ≈ 2.3f0
        @test sarsa_update!(q_agent, (1, 1), 1, 1, (2, 1), 2, true) ≈ -1.3f0
        @test q_values!(q_agent, (1, 1))[1] ≈ 1.65f0
        @test select_action(q_agent, (1, 1); explore = false) == 1
        @test epsilon_schedule(0) == 1.0f0
        @test epsilon_schedule(10_000) == 0.05f0
        @test exponential_epsilon_schedule(0; start = 1, stop = 0.1, decay = 0.9) ≈ 1.0f0
        @test exponential_epsilon_schedule(1; start = 1, stop = 0.1, decay = 0.9) ≈
              0.1f0 + 0.9f0 * 0.9f0
        @test exponential_epsilon_schedule(1000; start = 1, stop = 0.05, decay = 0.99) >= 0.05f0
        @test_throws ArgumentError exponential_epsilon_schedule(0; decay = 0)
        @test_throws ArgumentError exponential_epsilon_schedule(0; start = 0.1, stop = 0.5)
    end

    @testset "typed replay, prioritized replay, and n-step returns" begin
        transition(index; terminal = false) = Transition(
            Float32[index, index + 1],
            1,
            1,
            Float32[index + 1, index + 2],
            terminal,
        )
        replay = ReplayBuffer{Transition{Vector{Float32}}}(3; rng = copy(TEST_RNG))
        prefill!(replay, (transition(index) for index in 1:4))
        @test length(replay) == 3
        @test sort([first(item.state) for item in replay.storage]) == Float32[2, 3, 4]
        @test length(sample_batch(replay, 2)) == 2

        prioritized = PrioritizedReplayBuffer{Transition{Vector{Float32}}}(
            3;
            rng = copy(TEST_RNG),
        )
        for index in 1:3
            push!(prioritized, transition(index); priority = index)
        end
        batch, indices, weights = sample_batch(prioritized, 3; beta = 0.5)
        @test length(batch) == length(indices) == length(weights) == 3
        @test all(0 .< weights .<= 1)
        update_priorities!(prioritized, [1, 2], [10, -5])
        @test prioritized.priorities[1] > prioritized.priorities[2] > 0

        accumulator = NStepAccumulator{Vector{Float32}}(3, 0.9)
        @test isempty(push!(accumulator, transition(1)))
        @test isempty(push!(accumulator, transition(2)))
        emitted = push!(accumulator, transition(3))
        @test length(emitted) == 1
        @test emitted[1].reward ≈ 2.71f0
        @test emitted[1].n_steps == 3
        flushed = push!(accumulator, transition(4; terminal = true))
        @test length(flushed) == 3
        @test all(item.terminated for item in flushed)
        @test getfield.(flushed, :n_steps) == [3, 2, 1]
    end

    @testset "network components and target synchronization" begin
        input = rand(TEST_RNG, Float32, 4, 3)
        dueling = DuelingNetwork(4, 3; hidden_dim = 8)
        @test size(dueling(input)) == (3, 3)

        noisy = NoisyDense(4, 3; rng = copy(TEST_RNG))
        before = noisy(input)
        reset_noise!(noisy; rng = MersenneTwister(7))
        @test noisy(input) != before
        enable_noise!(noisy, false)
        @test noisy(input) == noisy(input)

        actor_critic = ActorCriticNetwork(4, 3; hidden_dim = 8)
        output = actor_critic(input)
        @test size(output.logits) == (3, 3)
        @test size(output.values) == (3,)

        source = Flux.Dense(2 => 2)
        target = Flux.Dense(2 => 2)
        source.weight .= 2
        source.bias .= 3
        target.weight .= 0
        target.bias .= 0
        polyak_update!(target, source, 0.25)
        @test all(target.weight .== 0.5f0)
        @test all(target.bias .== 0.75f0)
        hard_update!(target, source)
        @test target.weight == source.weight
        @test target.bias == source.bias
    end

    @testset "DQN family" begin
        target_next = Float32[10 2; 5 20]
        online_next = Float32[0 9; 1 0]
        rewards = Float32[1, 1]
        terminated = Bool[false, true]
        @test dqn_targets(rewards, terminated, target_next; discount = 0.9) ≈ Float32[10, 1]
        @test dqn_targets(
            rewards,
            terminated,
            target_next;
            online_next_values = online_next,
            discount = 0.9,
        ) ≈ Float32[5.5, 1]
        @test dqn_targets(
            rewards,
            terminated,
            target_next;
            discount = 0.9,
            n_steps = [2, 3],
        ) ≈ Float32[9.1, 1]

        values = Float32[2 7; 5 3]
        @test JuliaFunRL.td_errors(values, [2, 1], Float32[4, 6]) == Float32[1, 1]
        loss, errors = dqn_loss(values, [2, 1], Float32[4, 6])
        @test errors == Float32[1, 1]
        @test loss ≈ 0.5f0
        @test_throws ArgumentError JuliaFunRL.td_errors(values, [1, 2], Float32[1, NaN])

        online = Flux.Chain(Flux.Dense(2 => 8, relu), Flux.Dense(8 => 2))
        target = deepcopy(online)
        optimizer_state = Flux.setup(Flux.Adam(1.0f-3), online)
        transitions = [
            Transition(Float32[0, 0], 1, 1, Float32[1, 0], false),
            Transition(Float32[1, 0], 2, -1, Float32[1, 1], true),
        ]
        update_loss, batch_td = dqn_update!(online, target, optimizer_state, transitions)
        @test isfinite(update_loss)
        @test length(batch_td) == 2
        @test all(isfinite, batch_td)
    end

    @testset "distributional DQN" begin
        support = Float32[-1, 0, 1]
        probabilities = zeros(Float32, 3, 2, 2)
        probabilities[:, 1, 1] .= Float32[0.2, 0.3, 0.5]
        probabilities[:, 2, 1] .= Float32[0.5, 0.3, 0.2]
        probabilities[:, 1, 2] .= Float32[0, 1, 0]
        probabilities[:, 2, 2] .= Float32[1, 0, 0]
        @test c51_expected_values(probabilities, support) ≈ Float32[0.3 0; -0.3 -1]

        next_probabilities = Float32[0.2 0.1; 0.3 0.2; 0.5 0.7]
        projected = c51_projection(
            next_probabilities,
            Float32[0, 0],
            Bool[false, true],
            support;
            discount = 1,
        )
        @test projected[:, 1] ≈ next_probabilities[:, 1]
        @test projected[:, 2] ≈ Float32[0, 1, 0]
        @test vec(sum(projected; dims = 1)) ≈ ones(Float32, 2)

        logits = zeros(Float32, 3, 2, 2)
        @test c51_loss(logits, [1, 2], projected) ≈ log(3.0f0)
        distribution_gradient = Flux.gradient(
            candidate -> c51_loss(candidate, [1, 2], projected),
            logits,
        )[1]
        @test all(isfinite, distribution_gradient)
    end

    @testset "policy gradients, A2C, and PPO" begin
        @test discounted_returns(Float32[1, 1]; discount = 0.9) ≈ Float32[1.9, 1]
        @test_throws ArgumentError discounted_returns(Float32[1, NaN])
        # n=1: G_t = r_t + γ·bootstrap for every non-terminal step
        @test n_step_returns(Float32[1, 2, 3]; n = 1, discount = 0.9, bootstrap = 0.5) ≈
              Float32[1.45, 2.45, 3.45]
        @test n_step_returns(Float32[1, 1, 1]; n = 2, discount = 1.0, bootstrap = 0) ≈
              Float32[2, 2, 1]
        @test n_step_returns(Float32[1, 1]; n = 2, discount = 0.5, terminated = Bool[true, false]) ≈
              Float32[1, 1]
        @test_throws ArgumentError n_step_returns(Float32[1]; n = 0)
        @test normalize_advantages(fill(2.0f0, 4)) == zeros(Float32, 4)
        advantages, returns = generalized_advantages(
            Float32[1, 2],
            Float32[0.5, 0.25],
            Float32[0.25, 0],
            Bool[false, true];
            normalize = false,
        )
        @test all(isfinite, advantages)
        @test returns ≈ advantages .+ Float32[0.5, 0.25]

        # Truncation bootstraps next_values but cuts the eligibility trace.
        adv_trunc, _ = generalized_advantages(
            Float32[1.0],
            Float32[0.0],
            Float32[10.0],
            Bool[false];
            truncated = Bool[true],
            discount = 1.0,
            lambda = 1.0,
            normalize = false,
        )
        @test adv_trunc[1] ≈ 11.0f0  # r + 1·V_next - V, no carry-in
        @test_throws DimensionMismatch generalized_advantages(
            Float32[1], Float32[0], Float32[0], Bool[false];
            truncated = Bool[true, false],
        )
        @test explained_variance(Float32[1, 2, 3], Float32[1, 2, 3]) ≈ 1
        @test explained_variance(Float32[1, 2, 3], Float32[0, 0, 0]) < 1
        @test explained_variance(Float32[5, 5, 5], Float32[1, 2, 3]) == 0
        @test_throws DimensionMismatch explained_variance(Float32[1], Float32[1, 2])

        logits = Float32[1 0; 0 1]
        actions = [1, 2]
        logprobs = action_logprobs(logits, actions)
        @test all(logprobs .< 0)
        @test all(categorical_entropy(logits) .> 0)
        @test isfinite(reinforce_loss(logits, actions, Float32[1, 2]))

        actor_critic = actor_critic_loss(
            logits,
            Float32[0.1, 0.2],
            actions,
            Float32[1, 2],
            Float32[0.5, -0.5],
        )
        @test all(isfinite, actor_critic)

        ppo = ppo_loss(
            logits,
            Float32[0.1, 0.2],
            actions,
            logprobs,
            Float32[0.1, 0.2],
            Float32[1, 2],
            Float32[0.5, -0.5],
        )
        @test isfinite(ppo.loss)
        @test ppo.approximate_kl ≈ 0 atol = 1.0f-6
        @test ppo.clip_fraction == 0
        @test approximate_kl(logprobs, logprobs) ≈ 0 atol = 1.0f-6
        @test policy_clip_fraction(logprobs, logprobs) == 0
        shifted = logprobs .+ Float32[1.0, -0.5]
        @test approximate_kl(shifted, logprobs) > 0
        @test policy_clip_fraction(shifted, logprobs; clip_ratio = 0.05) > 0
        @test importance_sampling_ratio(logprobs, logprobs) ≈ ones(Float32, length(logprobs))
        @test importance_sampling_ratio(shifted, logprobs) ≈ exp.(shifted .- logprobs)
        clipped = clipped_importance_ratio(shifted, logprobs; clip_ratio = 0.2)
        @test all(0.8f0 .<= clipped .<= 1.2f0)
        @test clipped_importance_ratio(logprobs, logprobs) ≈ ones(Float32, length(logprobs))
        @test_throws ArgumentError clipped_importance_ratio(logprobs, logprobs; clip_ratio = 0)
        @test_throws DimensionMismatch approximate_kl(Float32[1], Float32[1, 2])
        @test_throws ArgumentError policy_clip_fraction(logprobs, logprobs; clip_ratio = 0)
        @test_throws ArgumentError importance_sampling_ratio(Float32[], Float32[])
    end

    @testset "Retrace, ACER, and DDPG" begin
        retrace = retrace_targets(
            Float32[1, 1],
            Float32[0.5, 0.25],
            Float32[0.4, 0.2],
            Float32[2, 0.5],
            Bool[false, true];
            discount = 0.9,
        )
        @test retrace ≈ Float32[1.680625, 1] atol = 1.0f-5

        logits = Float32[1 0; 0 1]
        q_values = Float32[2 1; 0 3]
        behavior = fill(0.5f0, 2, 2)
        acer = acer_loss(logits, q_values, [1, 2], behavior, Float32[1.5, 2.5])
        @test all(isfinite, acer)
        acer_gradients = Flux.gradient(
            (actor_logits, critic_values) -> acer_loss(
                actor_logits,
                critic_values,
                [1, 2],
                behavior,
                Float32[1.5, 2.5],
            ).loss,
            logits,
            q_values,
        )
        @test all(isfinite, acer_gradients[1])
        @test all(isfinite, acer_gradients[2])

        noise = OUNoise(3; rng = copy(TEST_RNG))
        sample = sample_noise!(noise)
        @test length(sample) == 3
        @test reset!(noise).state == zeros(Float32, 3)
        @test ddpg_targets(Float32[1, 2], Bool[false, true], Float32[3, 4]; discount = 0.5) ≈
              Float32[2.5, 2]

        actor = Flux.Chain(Flux.Dense(2 => 4, relu), Flux.Dense(4 => 1, tanh))
        critic = Flux.Chain(Flux.Dense(3 => 4, relu), Flux.Dense(4 => 1))
        states = rand(TEST_RNG, Float32, 2, 3)
        actions = rand(TEST_RNG, Float32, 1, 3)
        @test isfinite(ddpg_actor_loss(actor, critic, states))
        @test isfinite(ddpg_critic_loss(critic, states, actions, Float32[1, 0, -1]))
    end

    @testset "TRPO numerical tools and preference objectives" begin
        matrix = Float32[4 1; 1 3]
        right_hand_side = Float32[1, 2]
        solution = conjugate_gradient(x -> matrix * x, right_hand_side; max_iterations = 10)
        @test matrix * solution ≈ right_hand_side atol = 1.0f-5

        candidate, accepted, fraction = backtracking_line_search(
            x -> sum(abs2, x),
            x -> sum(abs2, x),
            Float32[1, 1],
            Float32[-0.5, -0.5];
            maximum_constraint = 1,
            expected_improvement = 0.5,
        )
        @test accepted
        @test fraction == 1
        @test sum(abs2, candidate) < 2

        neutral_dpo = dpo_loss(Float32[0], Float32[0], Float32[0], Float32[0])
        preferred_dpo = dpo_loss(Float32[2], Float32[-2], Float32[0], Float32[0])
        @test preferred_dpo < neutral_dpo
        @test isfinite(Flux.gradient(
            chosen -> dpo_loss(chosen, Float32[-2], Float32[0], Float32[0]),
            Float32[2],
        )[1][1])
        @test grpo_advantages(fill(1.0f0, 4)) == zeros(Float32, 4)
        grouped = grpo_advantages(Float32[1, 2, 3, 4])
        @test sum(grouped) ≈ 0 atol = 1.0f-6
        @test isfinite(grpo_loss(grouped, grouped, grouped, grouped))
    end

    @testset "invalid inputs fail early" begin
        @test_throws ArgumentError GridWorld(size = (0, 2))
        @test_throws ArgumentError epsilon_schedule(-1)
        @test_throws ArgumentError sample_categorical(Float32[0, 0])
        @test_throws ArgumentError c51_projection(
            Float32[1.1; -0.1;;],
            Float32[0],
            Bool[false],
            Float32[-1, 1],
        )
        @test_throws ArgumentError retrace_targets(
            Float32[1],
            Float32[0],
            Float32[0],
            Float32[-1],
            Bool[true],
        )
        @test_throws ArgumentError dpo_loss(Float32[], Float32[], Float32[], Float32[])
    end
end

@testset "stable advantage normalization" begin
    @test normalize_advantages(fill(0.1f0, 1000)) == zeros(Float32, 1000)
    @test normalize_advantages(Float32[-1e30, 1e30]) ≈ Float32[-1, 1]
    @test normalize_advantages([-1e300, 1e300]) ≈ [-1, 1]
    @test_throws ArgumentError normalize_advantages([NaN, 1.0])
    @test_throws ArgumentError normalize_advantages([1.0, 2.0]; epsilon=Inf)
end

@testset "advantage normalization preserves differences at large offsets" begin
    for baseline in (1f8, 1e16)
        @test normalize_advantages([baseline, nextfloat(baseline)]) ≈ [-1, 1]
        @test eltype(normalize_advantages([baseline, nextfloat(baseline)])) == typeof(baseline)
    end
    @test normalize_advantages([typemin(Int), typemax(Int)]) ≈ [-1, 1]
    @test normalize_advantages(reshape(Float32[1e8, nextfloat(1f8)], 1, 2)) ≈ reshape([-1, 1], 1, 2)
    @test normalize_advantages([1.0, 1.0 + 1e-9]) == [0, 0]
end

_n_step_attempt(f) = try f() catch error; error end
@testset "N-step reward precision and stream transactions" begin
    m = floatmax(Float32)
    @test n_step_returns(Float32[m,1,-m]; n=3,discount=1) == Float32[1,-m,-m]
    @test n_step_returns(Float32[m,m,-m]; n=3,discount=1) == Float32[m,0,-m]
    sparse = zeros(Float32,151); sparse[end] = m
    @test first(n_step_returns(sparse; n=151,discount=.5)) ≈ Float32(Float64(m)*2.0^-150)
    @test _n_step_attempt(() -> n_step_returns(Float32[1]; n=1,terminated=[true],bootstrap=NaN)) == Float32[1]
    @test _n_step_attempt(() -> n_step_returns(Float32[1]; n=1,discount=0,bootstrap=Inf)) == Float32[1]
    @test_throws ArgumentError Transition(0,1,1e100,1,false)
    acc = NStepAccumulator{Int}(3,1)
    push!(acc,Transition(0,1,m,1,false))
    push!(acc,Transition(1,1,m,2,false))
    saved = copy(acc.queue)
    @test_throws ArgumentError push!(acc,Transition(2,1,0,3,false))
    @test acc.queue == saved
    replacement = _n_step_attempt(() -> push!(acc,Transition(2,1,-m,3,true)))
    @test replacement isa Vector{Transition{Int}}
    if replacement isa Vector{Transition{Int}}
        @test getproperty.(replacement,:reward) == Float32[m,0,-m]
        @test isempty(acc.queue)
    end
end

@testset "DQN batch layout and discounted bootstrap range" begin
    m = floatmax(Float32)
    @test dqn_targets(Float32[1 2], Bool[false false], Float32[3 4]; discount=1, n_steps=[1 1]) == Float32[4,6]
    @test dqn_targets(Float32[0], [false], fill(m,1,1); discount=.5, n_steps=[151]) ==
        Float32[Float64(m)*2.0^-151]
    @test dqn_targets([0.], [false], fill(floatmax(Float64),1,1); discount=.5, n_steps=[1075]) ≈ [2.0^-51]
end

@testset "N-step accumulator and target consistency" begin
    m = floatmax(Float32)
    nested = Float32[m,1e20,1,-m,-1e20]
    @test first(n_step_returns(nested;n=5,discount=1)) == 1f0
    acc_nested = NStepAccumulator{Int}(5,1)
    for i in 1:4
        push!(acc_nested,Transition(i,1,nested[i],i+1,false))
    end
    @test only(push!(acc_nested,Transition(5,1,nested[5],6,false))).reward == 1f0
    for rewards in (Float32[m,1,-m],Float32[m,m,-m],Float32[1,2,3])
        acc = NStepAccumulator{Int}(3,1.)
        @test isempty(push!(acc,Transition(0,1,rewards[1],1,false)))
        @test isempty(push!(acc,Transition(1,1,rewards[2],2,false)))
        emitted = push!(acc,Transition(2,1,rewards[3],3,true))
        @test getproperty.(emitted,:reward) == n_step_returns(rewards;n=3,discount=1,terminated=[false,false,true])
        @test getproperty.(emitted,:n_steps) == [3,2,1]
        @test all(t -> t.terminated && t.next_state==3, emitted)
        @test isempty(acc.queue)
    end
    acc = NStepAccumulator{Int}(151,.5)
    premature = Transition{Int}[]
    for i in 1:150
        append!(premature,push!(acc,Transition(i,1,0,i+1,false)))
    end
    @test isempty(premature)
    emitted = only(push!(acc,Transition(151,1,m,152,false)))
    @test emitted.reward == Float32(Float64(m)*2.0^-150)
    @test emitted.n_steps == 151

    # A later flush window overflows, while the first emitted window is valid.
    # No part of the queue may be committed until all flush results validate.
    acc = NStepAccumulator{Int}(3,1.)
    push!(acc,Transition(0,1,-m,1,false))
    push!(acc,Transition(1,1,m,2,false))
    before = copy(acc.queue)
    @test_throws ArgumentError push!(acc,Transition(2,1,m,3,true))
    @test acc.queue == before
    emitted = push!(acc,Transition(2,1,-m,3,true))
    @test getproperty.(emitted,:reward) == Float32[-m,0,-m]
    @test isempty(acc.queue)

    acc = NStepAccumulator{Int}(3,1.)
    push!(acc,Transition(0,1,1,1,false))
    before = copy(acc.queue)
    raw_invalid = Transition{Int}(1,1,Inf32,2,false,1)
    @test_throws ArgumentError push!(acc,raw_invalid)
    @test acc.queue == before
    @test_throws ArgumentError n_step_returns(Float32[m,m];n=2,discount=1)
    @test_throws ArgumentError n_step_returns([1e100];n=1)
    @test_throws ArgumentError n_step_returns([1.];terminated=[.5])

    # Only bootstrap values actually selected by the horizon are required.
    @test n_step_returns(Float32[1,2];n=1,discount=.5,bootstrap=[NaN,3.]) == Float32[2.5,2]
    @test_throws ArgumentError n_step_returns(Float32[1,2];n=1,discount=.5,bootstrap=[0.,NaN])
    @test n_step_returns(Float32[1,2];n=2,discount=.5,terminated=[true,false],bootstrap=NaN) == Float32[1,2]
    @test n_step_returns(Float32[1,2];n=1,discount=0,bootstrap=[NaN,Inf]) == Float32[1,2]

    for gamma in (0.,.5,.9,1.)
        rewards = Float32[1.,-2.,.75]
        flags = Bool[false,true,false]
        expected = n_step_returns(rewards;n=1,discount=gamma,bootstrap=3.,terminated=flags)
        target = dqn_targets(rewards,flags,fill(3f0,1,3);discount=gamma)
        @test target ≈ expected
        @test eltype(target) == Float32
        @test dqn_targets(reshape(rewards,1,:),reshape(flags,1,:),fill(3f0,1,3);
            discount=gamma,n_steps=ones(Int,1,3)) == target
    end
    q = Float32[m NaN; 1 NaN]
    online = Float32[2 NaN; 1 NaN]
    @test dqn_targets(Float32[0 1],Bool[false true],q;online_next_values=online,
        discount=.5,n_steps=[151 1]) == Float32[Float64(m)*2.0^-151,1]
    @test eltype(dqn_targets([0.],[false],ones(Float64,1,1))) == Float64
end

@testset "DQN per-transition loss shapes and stable weights" begin
    q = Float32[1 4; 2 8]
    @test gather_actions(q,[2 1]) == Float32[2,4]
    @test JuliaFunRL.td_errors(q,[2,1],Float32[1 2]) == Float32[1,2]
    @test first(dqn_loss(q,[2 1],Float32[1 2];weights=Float32[1 0])) == .5
    @test huber_loss(Float32[1,3];weights=Float32[1 0]) == .5
    for T in (Float32,Float64)
        m = floatmax(T)
        @test huber_loss(Float32[1,3];weights=T[m,m]) ≈ 1.5
    end
    @test only(Flux.gradient(x -> huber_loss(x),[floatmax(Float32)])) == Float32[1]
    for invalid in (1.5,1.0,true)
        @test_throws ArgumentError dqn_targets([0.],[false],ones(1,1);n_steps=[invalid])
    end
end

@testset "DQN layout invariance and analytic gradients" begin
    q = Float32[1 4;2 8]
    layouts(v) = (v,reshape(v,1,:),reshape(v,:,1))
    for actions in layouts([2,1]), targets in layouts(Float32[1,2])
        loss, errors = dqn_loss(q,actions,targets;weights=Float32[1 0])
        @test (loss,errors) == (.5,Float32[1,2])
        @test gather_actions(q,actions) == Float32[2,4]
    end
    for errors in layouts(Float32[1,3]), weights in layouts(Float32[1,3])
        @test huber_loss(errors;weights) == 2.
    end
    gradient = only(Flux.gradient(x ->
        first(dqn_loss(x,[2 1],Float32[1 2];weights=Float32[1 3])),q))
    @test gradient ≈ Float32[0 .75;.25 0]
    grad_huber = only(Flux.gradient(x -> huber_loss(x;weights=[1 2 3 4]),
        reshape([-2.,0.,.5,3.],1,:)))
    @test grad_huber ≈ [-.1 0. .15 .4]
    @test only(Flux.gradient(x -> huber_loss(x),floatmax(Float32))) == 1f0
    @test only(Flux.gradient(x -> huber_loss(x),zeros(Float32,2))) == zeros(Float32,2)
    maximum_error = floatmax(Float64)
    @test huber_loss(fill(maximum_error,3)) == maximum_error
    @test huber_loss(fill(maximum_error,3);weights=fill(maximum_error,3)) == maximum_error
    grad_max = only(Flux.gradient(x -> huber_loss(x;weights=[1.,2.,3.]),fill(maximum_error,3)))
    @test grad_max ≈ [1/6,1/3,1/2]
    for actions in ([1.0,2.0],[true,false])
        @test_throws ArgumentError gather_actions(q,actions)
    end
    @test_throws BoundsError gather_actions(q,[0,1])
    @test_throws DimensionMismatch gather_actions(q,[1])
    @test_throws DimensionMismatch dqn_loss(q,[1,2],[1.])
    @test_throws DimensionMismatch huber_loss([1.,2.];weights=[1.])
    @test_throws ArgumentError huber_loss([1.,2.];weights=[0. 0.])
    for invalid in (NaN,Inf,-1.)
        @test_throws ArgumentError huber_loss([1.,2.];weights=[1. invalid])
    end
end

@testset "DQN updates agree for vector and row batches" begin
    transitions = [
        Transition(Float32[1,0],1,0,Float32[0,1],true),
        Transition(Float32[0,1],2,1,Float32[1,0],true)]
    function run_update(batch,weights)
        online = Dense(2=>2;bias=false)
        online.weight .= Float32[1 2;3 4]
        target = deepcopy(online)
        optimizer = Flux.setup(Flux.Descent(.1f0),online)
        loss,errors = dqn_update!(online,target,optimizer,batch;weights)
        return loss,errors,copy(online.weight)
    end
    vector = run_update(transitions,Float32[1,0])
    row = run_update(transitions,Float32[1 0])
    all_row = run_update(reshape(transitions,1,:),Float32[1 0])
    @test vector == row == all_row
    @test vector[1] == .5
    @test vector[2] ≈ Float32[.9,3]
    @test vector[3] ≈ Float32[.9 2;3 4]
    online = Dense(2=>2;bias=false)
    target = deepcopy(online)
    optimizer = Flux.setup(Flux.Descent(.1f0),online)
    before = copy(online.weight)
    @test_throws DimensionMismatch dqn_update!(online,target,optimizer,transitions;weights=ones(1,3))
    @test online.weight == before
end
include("test_indexed_replay.jl")
include("test_replay_sampling.jl")
include("test_policy_math.jl")
include("test_tabular.jl")
include(joinpath(@__DIR__, "..", "shared", "test_returns.jl"))
include("test_ppo_update.jl")
include("test_td3.jl")
include("test_sac.jl")
include("test_quantile_dqn.jl")
include("test_offline_rl.jl")
include("test_planning.jl")
include("test_rainbow_network.jl")
include("test_rainbow.jl")
include("test_bandits.jl")
include("test_traces.jl")
include("test_rnd.jl")
include("test_bcq.jl")
include("test_iqn.jl")
include("test_continuous_ppo.jl")
include("test_double_q.jl")
include("test_sweeping.jl")
include("test_td3_bc.jl")
include("test_icm.jl")
include("test_discrete_actor_critic.jl")
include("test_imitation.jl")
include("test_value_decomposition.jl")
include("test_vtrace.jl")
include("test_options.jl")
include("test_monte_carlo.jl")
include("test_multiagent_policy.jl")
include("test_fqf.jl")
include("test_continuous_offline.jl")
include("test_continuous_cql.jl")
include("test_maddpg.jl")
include("test_option_critic.jl")
include("test_finite_mdp.jl")
include("test_tree_search.jl")
include("test_alphazero.jl")
include("test_shooting.jl")
include("test_continuous_bcq.jl")
include("test_continuous_imitation.jl")
include("test_mbpo.jl")
include("test_off_policy_evaluation.jl")
include("test_batch_control.jl")
include("test_contextual_bandits.jl")
include("test_policy_search.jl")
include("test_meta_policy.jl")
include("test_rl2.jl")
include("test_recurrent_dqn.jl")
include("test_recurrent_rescaling.jl")
include("test_recurrent_actor.jl")
include("test_apex_actor.jl")
include("test_recurrent_workers.jl")
include("test_decision_transformer.jl")
include("test_true_online.jl")
include("test_expectile_control.jl")
include("test_optimistic_model.jl")
include("test_least_squares.jl")
include("test_delayed_choice.jl")
