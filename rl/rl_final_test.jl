using Test
using Flux
using LinearAlgebra
using Random

include("rl_final.jl")
using .JuliaFunRL

const TEST_RNG = MersenneTwister(20260822)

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
