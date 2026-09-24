using Test
using Lux
using LinearAlgebra
import NNlib
using Random

include("exp_final.jl")
using .JuliaFunExperiments

const TEST_RNG = MersenneTwister(20260822)

@testset "JuliaFunExperiments" begin
    @testset "classification models and metrics" begin
        input = rand(TEST_RNG, Float32, 32, 32, 3, 2)
        models = (
            SimpleCNN(widths = (8, 16)),
            ConvMixer(dim = 8, depth = 2, kernel_size = 3, patch_size = 4),
            ResNet20(),
        )
        for model in models
            parameters, states = Lux.setup(copy(TEST_RNG), model)
            logits, _ = model(input, parameters, Lux.testmode(states))
            @test size(logits) == (10, 2)
            @test all(isfinite, logits)
        end

        logits = Float32[4 0; 0 3; -1 -1]
        @test accuracy_from_logits(logits, [1, 2]) == 1
        @test accuracy_from_logits(logits, Float32[1 0; 0 1; 0 0]) == 1
        @test cross_entropy_from_logits(logits, [1, 2]) < 0.1
        @test linear_schedule(5, 0, 10, 0, 1) == 0.5
        @test linear_schedule(20, 0, 10, 0, 1) == 1
        @test cosine_schedule(0, 10, 1, 0) == 1
        @test cosine_schedule(10, 10, 1, 0) ≈ 0 atol = 1.0e-7
        @test_throws ArgumentError cosine_schedule(NaN, 10, 1, 0)
    end

    @testset "generative numerical kernels" begin
        times = reshape(Float32[0, 0.5], 1, 1, 1, 2)
        embedding = sinusoidal_embedding(times, 1, 100, 8)
        @test size(embedding) == (1, 1, 8, 2)
        @test embedding[:, :, 1:4, 1] == zeros(Float32, 1, 1, 4)
        @test embedding[:, :, 5:8, 1] == ones(Float32, 1, 1, 4)

        input = ones(Float32, 2, 2, 1, 2)
        reconstruction = zeros(Float32, size(input))
        latent_mean = zeros(Float32, 3, 2)
        latent_log_variance = zeros(Float32, 3, 2)
        objective = vae_objective(
            reconstruction,
            input,
            latent_mean,
            latent_log_variance,
        )
        @test objective.reconstruction_loss == 4
        @test objective.kl_loss == 0
        @test objective.loss == 4
        @test size(reparameterize(copy(TEST_RNG), latent_mean, latent_log_variance)) == (3, 2)

        noise_rates, signal_rates = diffusion_rates(times)
        @test noise_rates .^ 2 .+ signal_rates .^ 2 ≈ ones(Float32, size(times))
        clean = rand(TEST_RNG, Float32, 2, 2, 1, 2)
        noise = rand(TEST_RNG, Float32, size(clean))
        noisy = signal_rates .* clean .+ noise_rates .* noise
        @test ddim_denoise(noisy, noise, noise_rates, signal_rates) ≈ clean atol = 1.0f-5
        predicted, next_noisy = ddim_step(
            noisy,
            noise,
            noise_rates,
            signal_rates,
            zero.(noise_rates),
            one.(signal_rates),
        )
        @test predicted ≈ clean atol = 1.0f-5
        @test next_noisy ≈ clean atol = 1.0f-5

        flow = flow_matching_pair(copy(TEST_RNG), clean; times = times)
        @test flow.input ≈ times .* clean .+ (1 .- times) .* flow.noise
        @test flow.target_velocity ≈ clean .- flow.noise
        euler = integrate_flow((state, time) -> state, Float32[1]; steps = 20, method = :euler)
        heun = integrate_flow((state, time) -> state, Float32[1]; steps = 20, method = :heun)
        @test abs(heun[1] - exp(1)) < abs(euler[1] - exp(1))
    end

    @testset "PPO and GRPO" begin
        rewards = Float32[1, 1]
        values = Float32[0.5, 0.25]
        next_values = Float32[0.25, 0]
        advantages, returns = generalized_advantages(
            rewards,
            values,
            next_values,
            Bool[false, true];
            normalize = false,
        )
        @test advantages ≈ Float32[1.452875, 0.75] atol = 1.0f-5
        @test returns ≈ advantages .+ values

        masked = normalize_masked(Float32[1 2; 3 100], Float32[1 1; 1 0])
        @test masked[2, 2] == 0
        @test sum(masked .* Float32[1 1; 1 0]) ≈ 0 atol = 1.0f-6

        logits = reshape(Float32[2, 0, 0, 2], 2, 2, 1)
        actions = reshape(Float32[1, 0, 0, 1], 2, 2, 1)
        old_logprobs = sum(NNlib.logsoftmax(logits; dims = 1) .* actions; dims = 1)
        tensor = reshape(Float32[0.5, -0.5], 1, 2, 1)
        value_tensor = reshape(Float32[0.1, 0.2], 1, 2, 1)
        return_tensor = reshape(Float32[1, 2], 1, 2, 1)
        mask = ones(Float32, 1, 2, 1)
        ppo = ppo_objective(
            logits,
            actions,
            old_logprobs,
            tensor,
            value_tensor,
            value_tensor,
            return_tensor,
            mask,
        )
        @test isfinite(ppo.loss)
        @test ppo.approximate_kl ≈ 0 atol = 1.0f-6
        @test ppo.clip_fraction == 0

        padded_actions = cat(actions, zeros(Float32, 2, 2, 1); dims = 3)
        padded_logits = cat(logits, logits; dims = 3)
        padded_old = cat(old_logprobs, zeros(Float32, 1, 2, 1); dims = 3)
        padded_mask = cat(mask, zeros(Float32, 1, 2, 1); dims = 3)
        padded = ppo_objective(
            padded_logits,
            padded_actions,
            padded_old,
            cat(tensor, tensor; dims = 3),
            cat(value_tensor, value_tensor; dims = 3),
            cat(value_tensor, value_tensor; dims = 3),
            cat(return_tensor, return_tensor; dims = 3),
            padded_mask,
        )
        @test padded.loss ≈ ppo.loss atol = 1.0f-5

        @test group_advantages(fill(1.0f0, 4)) == zeros(Float32, 4)
        @test_throws ArgumentError group_advantages(Float32[1, NaN])
        grouped = group_advantages(Float32[1, 2, 3, 4])
        @test sum(grouped) ≈ 0 atol = 1.0f-6
        grpo = grpo_objective(grouped, grouped, grouped, grouped, ones(Float32, 4))
        @test isfinite(grpo)
        @test sample_categorical(copy(TEST_RNG), Float32[0, 1, 0]) == 2
    end

    @testset "prioritized n-step replay and C51" begin
        replay = PrioritizedNStepReplay{Vector{Float32}}(
            8;
            steps = 3,
            discount = 0.9,
            rng = copy(TEST_RNG),
        )
        transition(index; terminated = false, truncated = false) = push!(
            replay,
            Float32[index],
            1,
            1,
            Float32[index + 1],
            terminated;
            truncated,
        )
        @test transition(1) == 0
        @test transition(2) == 0
        @test transition(3) == 1
        @test transition(4; truncated = true) == 3
        @test length(replay) == 4
        @test isempty(replay.queue)
        @test replay.storage[1].reward ≈ 2.71f0
        @test replay.storage[1].steps == 3
        @test replay.storage[4].steps == 1
        @test replay.storage[4].bootstrap_discount ≈ 0.9f0
        @test !replay.storage[4].terminated

        batch, leaves, weights = sample_replay(replay, 3)
        @test length(batch) == length(leaves) == length(weights) == 3
        @test all(0 .< weights .<= 1)
        update_priorities!(replay, leaves, Float32[10, 5, 1])
        @test replay.maximum_raw_priority > 10
        leaf_start = replay.tree.capacity
        used_leaves = replay.tree.values[leaf_start:(leaf_start + replay.tree.size - 1)]
        @test total_priority(replay.tree) ≈ sum(used_leaves)

        terminated_replay = PrioritizedNStepReplay{Int}(8; steps = 3, discount = 0.5)
        push!(terminated_replay, 1, 1, 1.0f0, 2, false)
        push!(terminated_replay, 2, 1, 4.0f0, 3, true)
        @test terminated_replay.storage[1].reward ≈ 1.0f0 + 0.5f0 * 4.0f0
        @test terminated_replay.storage[1].steps == 2
        @test terminated_replay.storage[1].terminated
        @test terminated_replay.storage[1].bootstrap_discount == 0
        @test terminated_replay.storage[2].steps == 1
        @test isempty(terminated_replay.queue)

        support = Float32[-1, 0, 1]
        next_distribution = Float32[0.2 0.1; 0.3 0.2; 0.5 0.7]
        projected = c51_projection(
            next_distribution,
            Float32[0, 0],
            Bool[false, true],
            support;
            bootstrap_discounts = Float32[1, 0],
        )
        @test projected[:, 1] ≈ next_distribution[:, 1]
        @test projected[:, 2] ≈ Float32[0, 1, 0]
        @test vec(sum(projected; dims = 1)) ≈ ones(Float32, 2)

        probabilities = fill(1.0f0 / 3, 3, 2, 2)
        rainbow = rainbow_objective(probabilities, [1, 2], projected; weights = Float32[1, 0.5])
        @test rainbow.loss ≈ log(3.0f0)
        @test length(rainbow.priority_errors) == 2
    end

    @testset "Qwen inference primitives" begin
        spec = Qwen3Spec("0.6B")
        @test spec.embedding_dimension == 1024
        @test spec.heads % spec.key_value_groups == 0
        @test get_padded_size(513, 4096) == 1024
        tokens = reshape(Int32[1, 2, 3, 4], 2, 2)
        padded, mask_length = pad_token_ids(
            tokens,
            4,
            0;
            next_token = reshape(Int32[5, 6], 1, 2),
        )
        @test size(padded) == (4, 2)
        @test padded[3, :] == Int32[5, 6]
        @test mask_length == 1

        cosines, sines = rotary_cache(4, 8)
        values = rand(TEST_RNG, Float32, 4, 2, 3, 1)
        rotated = apply_rope(values, cosines, sines)
        @test size(rotated) == size(values)
        @test norm(rotated[:, 1, 2, 1]) ≈ norm(values[:, 1, 2, 1]) atol = 1.0f-5

        cache = KVCache(Float32, 4, 2, 8, 1)
        keys = rand(TEST_RNG, Float32, 4, 2, 3, 1)
        values_cache = rand(TEST_RNG, Float32, 4, 2, 3, 1)
        append_cache!(cache, keys, values_cache)
        @test cache.length == 3
        @test Array(cached_keys(cache)) == keys
        @test Array(cached_values(cache)) == values_cache
        @test reset!(cache).length == 0

        @test sample_token(copy(TEST_RNG), Float32[1, 5, 2], SamplingConfig(temperature = 0)) == 2
        sampled = sample_token(
            copy(TEST_RNG),
            Float32[1, 5, 2],
            SamplingConfig(temperature = 1, top_k = 1),
        )
        @test sampled == 2
    end

    @testset "invalid inputs fail early" begin
        @test_throws ArgumentError ConvMixer(patch_size = 3)
        @test_throws ArgumentError sinusoidal_embedding(zeros(Float32, 1, 1, 1, 1), 1, 2, 3)
        @test_throws ArgumentError diffusion_rates(Float32[-0.1])
        @test_throws ArgumentError integrate_flow((state, time) -> state, Float32[1]; method = :rk4)
        @test_throws ArgumentError sample_categorical(copy(TEST_RNG), Float32[0, 0])
        @test_throws ArgumentError SumTree(3)
        @test_throws ArgumentError get_padded_size(4097, 4096)
        @test_throws ArgumentError Qwen3Spec("unknown")
        @test_throws ArgumentError c51_projection(
            Float32[0.2 0.1; 0.3 0.2; 0.5 0.7],
            Float32[0, NaN],
            Bool[false, true],
            Float32[-1, 0, 1];
            bootstrap_discounts = Float32[1, 0],
        )
        @test_throws ArgumentError sample_token(
            copy(TEST_RNG),
            Float32[1, 2],
            SamplingConfig(top_k = 3),
        )
    end
end
