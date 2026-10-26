using Test
using Lux
using LinearAlgebra
import NNlib
using Random

include("exp_final.jl")
using .JuliaFunExperiments

const TEST_RNG = MersenneTwister(20260822)

# Returns one fixed uniform variate, to hit sampling boundaries deterministically.
struct FixedUniformRNG <: AbstractRNG
    value::Float64
end
Random.rand(rng::FixedUniformRNG) = rng.value
Random.rand(rng::FixedUniformRNG, ::Type{Float32}) = Float32(rng.value)

# Float64 reference C51 projection on the exact support vmin + (j - 1)Δ.
function reference_c51(next_distribution, rewards, terminated, minimum_value, maximum_value, discounts)
    atoms = size(next_distribution, 1)
    spacing = (maximum_value - minimum_value) / (atoms - 1)
    projected = zeros(atoms, size(next_distribution, 2))
    for batch in axes(next_distribution, 2), atom in 1:atoms
        discount = terminated[batch] ? 0.0 : Float64(discounts[batch])
        target = Float64(rewards[batch]) + discount * (minimum_value + (atom - 1) * spacing)
        location = (clamp(target, minimum_value, maximum_value) - minimum_value) / spacing
        lower, upper = floor(Int, location), ceil(Int, location)
        mass = next_distribution[atom, batch]
        if lower == upper
            projected[lower+1, batch] += mass
        else
            projected[lower+1, batch] += mass * (upper - location)
            projected[upper+1, batch] += mass * (location - lower)
        end
    end
    return projected
end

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
        @test top_k_accuracy(logits, [1, 2]; k = 1) == 1
        @test top_k_accuracy(Float32[1 5; 3 0; 2 4], [2, 3]; k = 1) == 0.5
        @test top_k_accuracy(Float32[1 5; 3 0; 2 4], [2, 3]; k = 2) == 1
        @test_throws ArgumentError top_k_accuracy(logits, [1, 2]; k = 0)
        @test_throws ArgumentError top_k_accuracy(logits, [1, 2]; k = 4)
        @test mean_reciprocal_rank(logits, [1, 2]) == 1
        # col1: logits [1,3,2] → order 2,3,1; label 2 → rank 1
        # col2: logits [5,0,4] → order 1,3,2; label 3 → rank 2 → MRR = (1+0.5)/2
        @test mean_reciprocal_rank(Float32[1 5; 3 0; 2 4], [2, 3]) == 0.75
        @test ndcg_at_k(logits, [1, 2]; k = 1) == 1
        # same batch: ranks 1 and 2 → NDCG = (1 + 1/log2(3)) / 2
        @test ndcg_at_k(Float32[1 5; 3 0; 2 4], [2, 3]; k = 2) ≈
              (1 + 1 / log2(3)) / 2
        @test ndcg_at_k(Float32[1 5; 3 0; 2 4], [2, 3]; k = 1) == 0.5  # only first hits
        @test_throws ArgumentError ndcg_at_k(logits, [1, 2]; k = 0)
        # MAP@k: ranks 1 and 2 → (1 + 0.5) / 2 = 0.75; @1 → only first hits → 0.5
        @test map_at_k(Float32[1 5; 3 0; 2 4], [2, 3]; k = 2) == 0.75
        @test map_at_k(Float32[1 5; 3 0; 2 4], [2, 3]; k = 1) == 0.5
        @test map_at_k(logits, [1, 2]; k = 1) == 1
        @test_throws ArgumentError map_at_k(logits, [1, 2]; k = 0)
        @test cross_entropy_from_logits(logits, [1, 2]) < 0.1
        @test linear_schedule(5, 0, 10, 0, 1) == 0.5
        @test linear_schedule(20, 0, 10, 0, 1) == 1
        @test cosine_schedule(0, 10, 1, 0) == 1
        @test cosine_schedule(10, 10, 1, 0) ≈ 0 atol = 1.0e-7
        @test_throws ArgumentError cosine_schedule(NaN, 10, 1, 0)
        @test warmup_cosine_schedule(0, 2, 10, 0, 1, 0) == 0
        @test warmup_cosine_schedule(2, 2, 10, 0, 1, 0) == 1
        @test warmup_cosine_schedule(10, 2, 10, 0, 1, 0) ≈ 0 atol = 1.0e-7
        @test warmup_cosine_schedule(1, 2, 10, 0, 1, 0) == 0.5
        @test_throws ArgumentError warmup_cosine_schedule(0, 11, 10, 0, 1, 0)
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
        mid = integrate_flow((state, time) -> state, Float32[1]; steps = 20, method = :midpoint)
        rk4 = integrate_flow((state, time) -> state, Float32[1]; steps = 20, method = :rk4)
        @test abs(heun[1] - exp(1)) < abs(euler[1] - exp(1))
        @test abs(mid[1] - exp(1)) < abs(euler[1] - exp(1))
        @test abs(rk4[1] - exp(1)) < abs(euler[1] - exp(1))
        # ∫ t dt from 0→1 = 1/2: midpoint/RK4 exact on linear slopes
        lin = integrate_flow((state, time) -> fill(Float32(time), size(state)), zeros(Float32, 1);
                             steps = 8, method = :midpoint)
        @test only(lin) ≈ 0.5f0 atol = 1.0f-5
        lin_rk4 = integrate_flow((state, time) -> fill(Float32(time), size(state)), zeros(Float32, 1);
                                 steps = 8, method = :rk4)
        @test only(lin_rk4) ≈ 0.5f0 atol = 1.0f-5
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
        for invalid in (NaN, Inf, -Inf)
            ignored = normalize_masked([1.0, 3.0, invalid], [1.0, 1.0, 0.0])
            @test ignored ≈ [-1.0, 1.0, 0.0]
            @test normalize_masked([1.0, invalid], [1.0, 0.0]) == [0.0, 0.0]
        end
        @test normalize_masked(Float32[1, 3, NaN], Float32[1, 1, 0]) ≈ Float32[-1, 1, 0]
        @test normalize_masked([1.0, 3.0, NaN], Bool[true, true, false]) ≈ [-1.0, 1.0, 0.0]
        @test_throws ArgumentError normalize_masked([1.0, 2.0], [-1.0, 2.0])
        @test_throws ArgumentError normalize_masked([1.0, 2.0], [NaN, 1.0])
        @test_throws ArgumentError normalize_masked([1.0, 2.0], [Inf, 1.0])
        @test_throws ArgumentError normalize_masked([1.0, 2.0], [0.0, 0.0])
        @test_throws ArgumentError normalize_masked([1.0, 2.0], [1.0, 1.0]; epsilon = Inf)
        @test_throws ArgumentError normalize_masked([1.0, 2.0], [1.0, 1.0]; epsilon = NaN)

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
        # A zero variate must not select a leading zero-weight category.
        @test sample_categorical(FixedUniformRNG(0.0), [0.0, 1.0, 0.0]) == 2
        @test sample_categorical(FixedUniformRNG(prevfloat(1.0)), [0.0, 1.0, 0.0]) == 2
        @test sample_categorical(FixedUniformRNG(0.5), [1.0, 0.0, 1.0, 0.0]) == 3
        # Finite weights whose total overflows keep their relative probabilities.
        expected_rng = MersenneTwister(42)
        expected = [rand(expected_rng) < 0.5 ? 1 : 2 for _ in 1:64]
        @test 1 in expected && 2 in expected
        for weight in (floatmax(Float32), floatmax(Float64), typemax(Int64))
            rng = MersenneTwister(42)
            @test [sample_categorical(rng, [weight, weight, zero(weight)]) for _ in 1:64] == expected
        end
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

        # Rounded parent sums must not route a sample into the empty leaf of a
        # partly filled tree: the last segment's mass rounds to prevfloat(total).
        rounding_replay = PrioritizedNStepReplay{Int}(
            4;
            steps = 1,
            alpha = 1,
            rng = FixedUniformRNG(prevfloat(1.0f0)),
        )
        for step in 1:3
            push!(rounding_replay, step, 1, 0.0f0, step + 1, false)
        end
        update_priorities!(rounding_replay, [4, 5, 6], Float32[0.03, 0.1, 0.75])
        _, rounding_leaves, rounding_weights = sample_replay(rounding_replay, 1)
        @test rounding_leaves == [6]
        @test rounding_weights == [1]
        tree = SumTree(4)
        for priority in Float32[3, 0.1, 10]
            JuliaFunExperiments._add!(tree, priority)
        end
        @test JuliaFunExperiments._sample_leaf(tree, prevfloat(total_priority(tree)))[2] == 3
        fuzz_rng = MersenneTwister(7)
        sampled_zero_leaf = false
        for _ in 1:200
            fuzz_tree = SumTree(16)
            for _ in 1:rand(fuzz_rng, 1:15)
                JuliaFunExperiments._add!(fuzz_tree, exp(3 * randn(fuzz_rng, Float32)))
            end
            fuzz_total = total_priority(fuzz_tree)
            for mass in (prevfloat(fuzz_total), min(rand(fuzz_rng, Float32) * fuzz_total, prevfloat(fuzz_total)))
                _, data_index, priority = JuliaFunExperiments._sample_leaf(fuzz_tree, mass)
                sampled_zero_leaf |= priority <= 0 || data_index > fuzz_tree.size
            end
        end
        @test !sampled_zero_leaf

        # A uniform support stored in Float32 is still uniform: the former fixed
        # 1e-6 gap tolerance rejected supports such as range(-20, 20; length = 51).
        wide_support = range(-20, 20; length = 51)
        wide_next = fill(1.0f0 / 51, 51, 3)
        wide_rewards = Float32[0.8, 0.3, -1.7]
        wide_terminated = Bool[true, false, false]
        wide_discounts = Float32[0.9, 1, 0.9]
        wide = c51_projection(
            wide_next,
            wide_rewards,
            wide_terminated,
            wide_support;
            bootstrap_discounts = wide_discounts,
        )
        @test vec(sum(wide; dims = 1)) ≈ ones(Float32, 3)
        @test wide ≈ reference_c51(wide_next, wide_rewards, wide_terminated, -20.0, 20.0, wide_discounts) atol = 1.0e-5
        @test c51_projection(
            wide_next[:, 1:1], Float32[0], Bool[false], collect(Float32, range(-30, 30; length = 51));
            bootstrap_discounts = Float32[1],
        ) ≈ wide_next[:, 1:1]
        @test_throws ArgumentError c51_projection(
            next_distribution, Float32[0, 0], Bool[false, true], Float32[-1, 0, 2];
            bootstrap_discounts = Float32[1, 0],
        )
        @test_throws ArgumentError c51_projection(
            next_distribution, Float32[0, 0], Bool[false, true], [-Inf, 0, Inf];
            bootstrap_discounts = Float32[1, 0],
        )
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
        for config in (SamplingConfig(temperature = 0.5f0),
                       SamplingConfig(temperature = 0.5f0, top_k = 2, top_p = 0.9f0, min_p = 0.1f0))
            @test all(==(1), [sample_token(
                MersenneTwister(seed), [floatmax(Float64), 0.0, -1.0], config,
            ) for seed in 1:20])
        end
        @test [sample_token(MersenneTwister(seed), fill(floatmax(Float64), 3),
                           SamplingConfig(temperature = 0.5f0)) for seed in 1:20] ==
              [sample_token(MersenneTwister(seed), zeros(3),
                           SamplingConfig(temperature = 0.5f0)) for seed in 1:20]
        # Softmax([5,0,0]) ≈ [0.986, 0.007, 0.007]; min_p=0.05 keeps only index 1.
        sharp_picks = [
            sample_token(
                MersenneTwister(i),
                Float32[5, 0, 0],
                SamplingConfig(temperature = 1, min_p = 0.05f0),
            ) for i = 1:25
        ]
        @test all(==(1), sharp_picks)
        @test_throws ArgumentError sample_token(
            copy(TEST_RNG),
            Float32[1, 2],
            SamplingConfig(min_p = -0.1f0),
        )
        @test_throws ArgumentError sample_token(
            copy(TEST_RNG),
            Float32[1, 2],
            SamplingConfig(min_p = 1.5f0),
        )
    end

    @testset "invalid inputs fail early" begin
        @test_throws ArgumentError ConvMixer(patch_size = 3)
        @test_throws ArgumentError sinusoidal_embedding(zeros(Float32, 1, 1, 1, 1), 1, 2, 3)
        @test_throws ArgumentError diffusion_rates(Float32[-0.1])
        @test_throws ArgumentError integrate_flow((state, time) -> state, Float32[1]; method = :dopri5)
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
