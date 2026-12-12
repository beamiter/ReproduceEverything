module JuliaFunExperiments

using LinearAlgebra: norm
using Lux
using NNlib: gelu, logsoftmax, relu
using Random
using Statistics: mean

export ClassificationConfig,
    SimpleCNN,
    ConvMixer,
    ResNet20,
    accuracy_from_logits,
    top_k_accuracy,
    mean_reciprocal_rank,
    ndcg_at_k,
    map_at_k,
    cross_entropy_from_logits,
    linear_schedule,
    cosine_schedule,
    warmup_cosine_schedule,
    sinusoidal_embedding,
    vae_objective,
    reparameterize,
    diffusion_rates,
    ddim_denoise,
    ddim_step,
    flow_matching_pair,
    integrate_flow,
    generalized_advantages,
    normalize_masked,
    ppo_objective,
    group_advantages,
    grpo_objective,
    sample_categorical,
    SumTree,
    total_priority,
    PrioritizedNStepReplay,
    ReplayTransition,
    sample_replay,
    update_priorities!,
    c51_projection,
    rainbow_objective,
    Qwen3Spec,
    get_padded_size,
    pad_token_ids,
    rotary_cache,
    apply_rope,
    KVCache,
    append_cache!,
    cached_keys,
    cached_values,
    reset!,
    SamplingConfig,
    sample_token

function _positive_integer(name::AbstractString, value::Integer)
    value > 0 || throw(ArgumentError("$name must be positive"))
    return Int(value)
end

function _probability(name::AbstractString, value::Real; open_lower::Bool = false)
    lower_ok = open_lower ? value > 0 : value >= 0
    lower_ok && value <= 1 && isfinite(value) || throw(ArgumentError(
        "$name must be finite and in $(open_lower ? "(0, 1]" : "[0, 1]")",
    ))
    return Float32(value)
end

function _finite_positive(name::AbstractString, value::Real)
    value > 0 && isfinite(value) || throw(ArgumentError("$name must be finite and positive"))
    return Float32(value)
end

function _check_finite(name::AbstractString, values)
    all(isfinite, values) || throw(ArgumentError("$name must contain only finite values"))
    return values
end

# -----------------------------------------------------------------------------
# Image classification
# -----------------------------------------------------------------------------

Base.@kwdef struct ClassificationConfig
    input_channels::Int = 3
    classes::Int = 10
    image_size::Tuple{Int,Int} = (32, 32)
end

function _validate(config::ClassificationConfig)
    _positive_integer("input_channels", config.input_channels)
    _positive_integer("classes", config.classes)
    all(>(0), config.image_size) || throw(ArgumentError("image dimensions must be positive"))
    return config
end

activation_layer(activation) = Base.BroadcastFunction(activation)

function conv_norm_activation(
    kernel,
    input_channels::Integer,
    output_channels::Integer,
    activation = relu;
    stride = 1,
    pad = Lux.SamePad(),
    groups = 1,
)
    input_channels = _positive_integer("input_channels", input_channels)
    output_channels = _positive_integer("output_channels", output_channels)
    return Lux.Chain(
        Lux.Conv(
            kernel,
            input_channels => output_channels;
            stride,
            pad,
            groups,
            use_bias = false,
        ),
        Lux.BatchNorm(output_channels),
        activation_layer(activation),
    )
end

function SimpleCNN(; config::ClassificationConfig = ClassificationConfig(), widths = (32, 64, 128))
    _validate(config)
    isempty(widths) && throw(ArgumentError("widths cannot be empty"))
    validated = Tuple(_positive_integer("width", width) for width in widths)
    blocks = ntuple(length(validated)) do index
        input_channels = index == 1 ? config.input_channels : validated[index-1]
        conv_norm_activation((3, 3), input_channels, validated[index]; stride = 2)
    end
    return Lux.Chain(
        blocks...,
        Lux.GlobalMeanPool(),
        Lux.FlattenLayer(),
        Lux.Dense(last(validated) => config.classes),
    )
end

function conv_activation_norm(
    kernel,
    input_channels::Integer,
    output_channels::Integer,
    activation = gelu;
    stride = 1,
    pad = Lux.SamePad(),
    groups = 1,
)
    input_channels = _positive_integer("input_channels", input_channels)
    output_channels = _positive_integer("output_channels", output_channels)
    return Lux.Chain(
        Lux.Conv(
            kernel,
            input_channels => output_channels;
            stride,
            pad,
            groups,
            use_bias = false,
        ),
        activation_layer(activation),
        Lux.BatchNorm(output_channels),
    )
end

function ConvMixer(;
    config::ClassificationConfig = ClassificationConfig(),
    dim::Integer = 256,
    depth::Integer = 8,
    kernel_size::Integer = 5,
    patch_size::Integer = 2,
)
    _validate(config)
    dim = _positive_integer("dim", dim)
    depth = _positive_integer("depth", depth)
    kernel_size = _positive_integer("kernel_size", kernel_size)
    patch_size = _positive_integer("patch_size", patch_size)
    all(size -> size % patch_size == 0, config.image_size) || throw(ArgumentError(
        "image dimensions must be divisible by patch_size",
    ))
    # Paper order is Conv → GELU → BatchNorm, including the depthwise residual branch.
    mixer_block() = Lux.Chain(
        Lux.SkipConnection(
            conv_activation_norm(
                (kernel_size, kernel_size),
                dim,
                dim,
                gelu;
                groups = dim,
            ),
            +,
        ),
        conv_activation_norm((1, 1), dim, dim, gelu),
    )
    return Lux.Chain(
        conv_activation_norm(
            (patch_size, patch_size),
            config.input_channels,
            dim,
            gelu;
            stride = patch_size,
            pad = 0,
        ),
        ntuple(_ -> mixer_block(), depth)...,
        Lux.GlobalMeanPool(),
        Lux.FlattenLayer(),
        Lux.Dense(dim => config.classes),
    )
end

function residual_block(input_channels::Integer, output_channels::Integer; stride::Integer = 1)
    input_channels = _positive_integer("input_channels", input_channels)
    output_channels = _positive_integer("output_channels", output_channels)
    stride = _positive_integer("stride", stride)
    shortcut = if input_channels == output_channels && stride == 1
        Lux.NoOpLayer()
    else
        Lux.Chain(
            Lux.Conv(
                (1, 1),
                input_channels => output_channels;
                stride,
                use_bias = false,
            ),
            Lux.BatchNorm(output_channels),
        )
    end
    body = Lux.Chain(
        conv_norm_activation(
            (3, 3),
            input_channels,
            output_channels,
            relu;
            stride,
        ),
        Lux.Conv(
            (3, 3),
            output_channels => output_channels;
            pad = Lux.SamePad(),
            use_bias = false,
        ),
        Lux.BatchNorm(output_channels),
    )
    return Lux.Chain(Lux.Parallel(+, shortcut, body), activation_layer(relu))
end

function ResNet20(; config::ClassificationConfig = ClassificationConfig())
    _validate(config)
    blocks = (
        ntuple(index -> residual_block(16, 16), 3)...,
        residual_block(16, 32; stride = 2),
        ntuple(index -> residual_block(32, 32), 2)...,
        residual_block(32, 64; stride = 2),
        ntuple(index -> residual_block(64, 64), 2)...,
    )
    return Lux.Chain(
        conv_norm_activation((3, 3), config.input_channels, 16),
        blocks...,
        Lux.GlobalMeanPool(),
        Lux.FlattenLayer(),
        Lux.Dense(64 => config.classes),
    )
end

function _label_indices(labels, classes::Integer, batch_size::Integer)
    if labels isa AbstractVector
        length(labels) == batch_size || throw(DimensionMismatch("labels must match batch size"))
        all(label -> 1 <= label <= classes, labels) || throw(ArgumentError(
            "class labels must use one-based indices",
        ))
        return Int.(labels)
    end
    size(labels) == (classes, batch_size) || throw(DimensionMismatch(
        "one-hot labels must match logits",
    ))
    return [argmax(view(labels, :, index)) for index in axes(labels, 2)]
end

function accuracy_from_logits(logits::AbstractMatrix, labels)
    classes, batch_size = size(logits)
    batch_size > 0 || throw(ArgumentError("batch cannot be empty"))
    targets = _label_indices(labels, classes, batch_size)
    predictions = [argmax(view(logits, :, index)) for index in axes(logits, 2)]
    return count(==(true), predictions .== targets) / batch_size
end

"""
Fraction of samples whose true class is among the top-`k` logit predictions.
`k == 1` matches [`accuracy_from_logits`](@ref).
"""
function top_k_accuracy(logits::AbstractMatrix, labels; k::Integer = 5)
    classes, batch_size = size(logits)
    batch_size > 0 || throw(ArgumentError("batch cannot be empty"))
    k = _positive_integer("k", k)
    k <= classes || throw(ArgumentError("k cannot exceed the number of classes"))
    targets = _label_indices(labels, classes, batch_size)
    hits = 0
    @inbounds for col in axes(logits, 2)
        ranking = partialsortperm(view(logits, :, col), 1:k; rev = true)
        hits += Int(targets[col] in ranking)
    end
    return hits / batch_size
end

"""
    mean_reciprocal_rank(logits, labels) -> Real

Mean reciprocal rank of the true class under descending logit order.
Perfect top-1 predictions yield `1`; worse ranks contribute `1/rank`.
"""
function mean_reciprocal_rank(logits::AbstractMatrix, labels)
    classes, batch_size = size(logits)
    batch_size > 0 || throw(ArgumentError("batch cannot be empty"))
    targets = _label_indices(labels, classes, batch_size)
    total = 0.0
    @inbounds for col in axes(logits, 2)
        order = sortperm(view(logits, :, col); rev = true)
        rank = findfirst(==(targets[col]), order)
        rank === nothing && throw(ArgumentError("label index out of range"))
        total += 1 / rank
    end
    return total / batch_size
end

"""
    ndcg_at_k(logits, labels; k=5) -> Real

Normalized discounted cumulative gain at cutoff `k` with binary relevance
(true class gain `1`, others `0`).  Perfect top-1 placement scores `1`.
"""
function ndcg_at_k(logits::AbstractMatrix, labels; k::Integer = 5)
    classes, batch_size = size(logits)
    batch_size > 0 || throw(ArgumentError("batch cannot be empty"))
    k = _positive_integer("k", k)
    k <= classes || throw(ArgumentError("k cannot exceed the number of classes"))
    targets = _label_indices(labels, classes, batch_size)
    idcg = 1 / log2(2)  # single relevant item at rank 1
    total = 0.0
    @inbounds for col in axes(logits, 2)
        ranking = partialsortperm(view(logits, :, col), 1:k; rev = true)
        dcg = 0.0
        for rank in 1:k
            if ranking[rank] == targets[col]
                dcg = 1 / log2(rank + 1)
                break
            end
        end
        total += dcg / idcg
    end
    return total / batch_size
end

"""
    map_at_k(logits, labels; k=5) -> Real

Mean average precision at cutoff `k` with binary relevance (true class = 1).
Equals `1/rank` when the true class is among the top-`k`, else `0`, then
averaged over the batch — matches single-label AP@k.
"""
function map_at_k(logits::AbstractMatrix, labels; k::Integer = 5)
    classes, batch_size = size(logits)
    batch_size > 0 || throw(ArgumentError("batch cannot be empty"))
    k = _positive_integer("k", k)
    k <= classes || throw(ArgumentError("k cannot exceed the number of classes"))
    targets = _label_indices(labels, classes, batch_size)
    total = 0.0
    @inbounds for col in axes(logits, 2)
        ranking = partialsortperm(view(logits, :, col), 1:k; rev = true)
        ap = 0.0
        for rank in 1:k
            if ranking[rank] == targets[col]
                ap = 1 / rank
                break
            end
        end
        total += ap
    end
    return total / batch_size
end

function cross_entropy_from_logits(logits::AbstractMatrix, labels)
    classes, batch_size = size(logits)
    batch_size > 0 || throw(ArgumentError("batch cannot be empty"))
    targets = _label_indices(labels, classes, batch_size)
    log_probabilities = logsoftmax(logits; dims = 1)
    return -mean(log_probabilities[CartesianIndex.(targets, axes(logits, 2))])
end

function linear_schedule(step::Real, start_step::Real, end_step::Real, start_value::Real, end_value::Real)
    end_step > start_step || throw(ArgumentError("end_step must exceed start_step"))
    all(isfinite, (step, start_step, end_step, start_value, end_value)) || throw(ArgumentError(
        "schedule inputs must be finite",
    ))
    fraction = clamp((step - start_step) / (end_step - start_step), 0, 1)
    return start_value + fraction * (end_value - start_value)
end

function cosine_schedule(step::Real, total_steps::Real, start_value::Real, end_value::Real)
    total_steps > 0 || throw(ArgumentError("total_steps must be positive"))
    all(isfinite, (step, total_steps, start_value, end_value)) || throw(ArgumentError(
        "schedule inputs must be finite",
    ))
    fraction = clamp(step / total_steps, 0, 1)
    weight = (1 + cos(pi * fraction)) / 2
    return end_value + weight * (start_value - end_value)
end

"""
Linear warmup from `start_value` → `peak_value` over `warmup_steps`, then cosine
decay from `peak_value` → `end_value` over the remaining steps until
`total_steps`.  Steps are clamped to `[0, total_steps]`.
"""
function warmup_cosine_schedule(
    step::Real,
    warmup_steps::Real,
    total_steps::Real,
    start_value::Real,
    peak_value::Real,
    end_value::Real = peak_value,
)
    total_steps > 0 || throw(ArgumentError("total_steps must be positive"))
    warmup_steps >= 0 || throw(ArgumentError("warmup_steps must be nonnegative"))
    warmup_steps <= total_steps || throw(ArgumentError("warmup_steps cannot exceed total_steps"))
    all(isfinite, (step, warmup_steps, total_steps, start_value, peak_value, end_value)) ||
        throw(ArgumentError("schedule inputs must be finite"))
    t = clamp(float(step), 0, float(total_steps))
    if warmup_steps > 0 && t <= warmup_steps
        return linear_schedule(t, 0, warmup_steps, start_value, peak_value)
    end
    decay_steps = total_steps - warmup_steps
    decay_steps == 0 && return float(peak_value)
    return cosine_schedule(t - warmup_steps, decay_steps, peak_value, end_value)
end

# -----------------------------------------------------------------------------
# Generative-model numerical kernels
# -----------------------------------------------------------------------------

function sinusoidal_embedding(times::AbstractArray{T,4}, min_frequency::Real, max_frequency::Real, dimensions::Integer) where {T}
    size(times)[1:3] == (1, 1, 1) || throw(DimensionMismatch(
        "times must have shape (1, 1, 1, batch)",
    ))
    dimensions = _positive_integer("dimensions", dimensions)
    iseven(dimensions) || throw(ArgumentError("dimensions must be even"))
    min_frequency > 0 && max_frequency >= min_frequency || throw(ArgumentError(
        "frequencies must satisfy 0 < min_frequency <= max_frequency",
    ))
    frequencies = exp.(range(T(log(min_frequency)), T(log(max_frequency)); length = dimensions ÷ 2))
    angles = T(2pi) .* times .* reshape(frequencies, 1, 1, :, 1)
    return cat(sin.(angles), cos.(angles); dims = 3)
end

function vae_objective(reconstruction, input, mean_values, log_variances; beta::Real = 1)
    size(reconstruction) == size(input) || throw(DimensionMismatch(
        "reconstruction and input must have equal shapes",
    ))
    size(mean_values) == size(log_variances) || throw(DimensionMismatch(
        "mean and log-variance must have equal shapes",
    ))
    beta >= 0 && isfinite(beta) || throw(ArgumentError("beta must be finite and nonnegative"))
    _check_finite("reconstruction", reconstruction)
    _check_finite("input", input)
    _check_finite("latent means", mean_values)
    _check_finite("latent log-variances", log_variances)
    batch_size = size(input, ndims(input))
    size(mean_values, ndims(mean_values)) == batch_size || throw(DimensionMismatch(
        "latent statistics must match the input batch",
    ))
    reconstruction_per_sample = vec(sum(abs2, reconstruction .- input; dims = 1:(ndims(input)-1)))
    bounded_log_variances = clamp.(log_variances, -20, 10)
    kl_per_sample = vec(-0.5 .* sum(
        1 .+ bounded_log_variances .- abs2.(mean_values) .- exp.(bounded_log_variances);
        dims = 1:(ndims(mean_values)-1),
    ))
    reconstruction_loss = mean(reconstruction_per_sample)
    kl_loss = mean(kl_per_sample)
    return (
        loss = reconstruction_loss + beta * kl_loss,
        reconstruction_loss = reconstruction_loss,
        kl_loss = kl_loss,
    )
end

function reparameterize(
    rng::AbstractRNG,
    mean_values,
    log_variances;
    minimum_log_variance::Real = -20,
    maximum_log_variance::Real = 10,
)
    size(mean_values) == size(log_variances) || throw(DimensionMismatch(
        "mean and log-variance must have equal shapes",
    ))
    minimum_log_variance < maximum_log_variance || throw(ArgumentError(
        "minimum_log_variance must be smaller than maximum_log_variance",
    ))
    bounded = clamp.(log_variances, minimum_log_variance, maximum_log_variance)
    noise = randn(rng, eltype(mean_values), size(mean_values))
    return mean_values .+ exp.(bounded ./ 2) .* noise
end

function diffusion_rates(times, minimum_signal_rate::Real = 0.02, maximum_signal_rate::Real = 0.95)
    0 < minimum_signal_rate < maximum_signal_rate <= 1 || throw(ArgumentError(
        "signal rates must satisfy 0 < minimum < maximum <= 1",
    ))
    all(value -> isfinite(value) && 0 <= value <= 1, times) || throw(ArgumentError(
        "diffusion times must be finite and in [0, 1]",
    ))
    start_angle = acos(maximum_signal_rate)
    end_angle = acos(minimum_signal_rate)
    angles = start_angle .+ (end_angle - start_angle) .* times
    return sin.(angles), cos.(angles)
end

function ddim_denoise(noisy_images, predicted_noise, noise_rates, signal_rates)
    size(noisy_images) == size(predicted_noise) || throw(DimensionMismatch(
        "noisy images and predicted noise must have equal shapes",
    ))
    all(>(0), signal_rates) || throw(ArgumentError("signal rates must be positive"))
    return (noisy_images .- noise_rates .* predicted_noise) ./ signal_rates
end

function ddim_step(noisy_images, predicted_noise, noise_rates, signal_rates, next_noise_rates, next_signal_rates)
    predicted_images = ddim_denoise(noisy_images, predicted_noise, noise_rates, signal_rates)
    next_noisy_images = next_signal_rates .* predicted_images .+ next_noise_rates .* predicted_noise
    return predicted_images, next_noisy_images
end

function flow_matching_pair(rng::AbstractRNG, target; times = nothing)
    batch_size = size(target, ndims(target))
    if times === nothing
        time_shape = ntuple(index -> index == ndims(target) ? batch_size : 1, ndims(target))
        times = rand(rng, eltype(target), time_shape)
    end
    size(times, ndims(times)) == batch_size || throw(DimensionMismatch(
        "times must match target batch size",
    ))
    all(value -> isfinite(value) && 0 <= value <= 1, times) || throw(ArgumentError(
        "times must be in [0, 1]",
    ))
    noise = randn(rng, eltype(target), size(target))
    interpolated = times .* target .+ (1 .- times) .* noise
    return (input = interpolated, times = times, target_velocity = target .- noise, noise = noise)
end

function integrate_flow(velocity, initial_state; steps::Integer = 50, method::Symbol = :heun)
    steps = _positive_integer("steps", steps)
    method in (:euler, :heun, :midpoint, :rk4) ||
        throw(ArgumentError("method must be :euler, :heun, :midpoint, or :rk4"))
    state = copy(initial_state)
    T = eltype(initial_state)
    step_size = one(T) / steps
    for index in 0:(steps-1)
        time = index * step_size
        first_slope = velocity(state, time)
        size(first_slope) == size(state) || throw(DimensionMismatch(
            "velocity must match state shape",
        ))
        if method === :euler
            state = state .+ step_size .* first_slope
        elseif method === :midpoint
            half = step_size / 2
            mid = state .+ half .* first_slope
            mid_slope = velocity(mid, time + half)
            size(mid_slope) == size(state) || throw(DimensionMismatch(
                "velocity must match state shape",
            ))
            state = state .+ step_size .* mid_slope
        elseif method === :heun
            predictor = state .+ step_size .* first_slope
            second_slope = velocity(predictor, time + step_size)
            size(second_slope) == size(state) || throw(DimensionMismatch(
                "velocity must match state shape",
            ))
            state = state .+ (step_size / 2) .* (first_slope .+ second_slope)
        else  # :rk4
            half = step_size / 2
            k2 = velocity(state .+ half .* first_slope, time + half)
            size(k2) == size(state) || throw(DimensionMismatch(
                "velocity must match state shape",
            ))
            k3 = velocity(state .+ half .* k2, time + half)
            size(k3) == size(state) || throw(DimensionMismatch(
                "velocity must match state shape",
            ))
            k4 = velocity(state .+ step_size .* k3, time + step_size)
            size(k4) == size(state) || throw(DimensionMismatch(
                "velocity must match state shape",
            ))
            state = state .+ (step_size / T(6)) .*
                (first_slope .+ T(2) .* k2 .+ T(2) .* k3 .+ k4)
        end
    end
    return state
end

# -----------------------------------------------------------------------------
# PPO and GRPO objectives
# -----------------------------------------------------------------------------

function _mask_total(mask)
    all(value -> isfinite(value) && value >= 0, mask) || throw(ArgumentError(
        "mask must contain finite nonnegative weights",
    ))
    total = sum(mask)
    isfinite(total) && total > 0 || throw(ArgumentError("mask must have a finite positive total"))
    return total
end

function _masked_mean(values, mask)
    size(values) == size(mask) || throw(DimensionMismatch("mask must match values"))
    total = _mask_total(mask)
    # Multiplication by a floating-point zero does not mask NaN or Inf.
    selected = ifelse.(iszero.(mask), zero(eltype(values)), values)
    return sum(selected .* mask) / total
end

function normalize_masked(values, mask; epsilon::Real = 1.0f-8)
    size(values) == size(mask) || throw(DimensionMismatch("mask must match values"))
    epsilon > 0 && isfinite(epsilon) || throw(ArgumentError("epsilon must be finite and positive"))
    # Validate weights with the existing masked-mean contract without summing
    # the potentially extreme input values.
    _mask_total(mask)
    W = promote_type(Float64, eltype(values), eltype(mask))
    R = typeof(zero(eltype(values)) / one(eltype(mask)))
    reference = W(values[findfirst(!iszero, mask)])
    shifted = ifelse.(iszero.(mask), zero(W), W.(values) .- reference)
    factor = one(W)
    if any(isinf, shifted)
        # Opposite finite extremes may overflow their difference. Halving
        # before subtracting represents the same deviations at half scale.
        shifted = ifelse.(iszero.(mask), zero(W), W.(values) ./ 2 .- reference / 2)
        factor = W(2)
    end
    peak = maximum(abs, shifted)
    iszero(peak) && return zero.(values)
    scaled = shifted ./ peak
    weights = W.(mask)
    total = sum(weights)
    center = sum(scaled .* weights) / total
    centered = ifelse.(iszero.(mask), zero(W), scaled .- center)
    residual_peak = maximum(abs, centered)
    iszero(residual_peak) && return zero.(values)
    residual = centered ./ residual_peak
    scale = sqrt(sum(abs2.(residual) .* weights) / total)
    # Compare without reconstructing a standard deviation that may overflow.
    scale <= (W(epsilon) / factor / peak / residual_peak) && return zero.(values)
    return R.(ifelse.(iszero.(mask), zero(W), (residual ./ scale) .* mask))
end

"""
    generalized_advantages(rewards, values, next_values, terminated;
                           valid=trues(size(rewards)), truncated=falses(size(rewards)), ...)

Compute GAE independently down each time-major batch column. Termination suppresses
bootstrap and the advantage trace. Truncation retains the supplied next-state
bootstrap but stops the trace before the following episode. Invalid entries reset
the trace and return zero advantages and returns, ignoring their stored data.
"""
function generalized_advantages(
    rewards,
    values,
    next_values,
    terminated;
    valid = trues(size(rewards)),
    truncated = falses(size(rewards)),
    discount::Real = 0.99,
    lambda::Real = 0.95,
    normalize::Bool = true,
)
    size(rewards) == size(values) == size(next_values) == size(terminated) == size(valid) == size(truncated) ||
        throw(DimensionMismatch("GAE inputs must have equal shapes"))
    for (name, flags) in (("terminated", terminated), ("truncated", truncated), ("valid", valid))
        all(value -> value == 0 || value == 1, flags) ||
            throw(ArgumentError("$name must contain only boolean flags or 0/1"))
    end
    discount = _probability("discount", discount)
    lambda = _probability("lambda", lambda)
    matrix_shape = ndims(rewards) == 1 ? (length(rewards), 1) : size(rewards)
    length(matrix_shape) == 2 || throw(DimensionMismatch("GAE inputs must be vectors or matrices"))
    rewards_matrix = reshape(rewards, matrix_shape)
    values_matrix = reshape(values, matrix_shape)
    next_matrix = reshape(next_values, matrix_shape)
    terminated_matrix = reshape(terminated, matrix_shape)
    valid_matrix = reshape(valid, matrix_shape)
    truncated_matrix = reshape(truncated, matrix_shape)
    advantages = zeros(Float64, matrix_shape)
    returns = zeros(Float32, matrix_shape)
    trace_discount = Float64(discount) * Float64(lambda)
    for batch in axes(advantages, 2)
        running = 0.0
        for step in reverse(axes(advantages, 1))
            if iszero(valid_matrix[step, batch])
                running = 0.0
                continue
            end
            terminal = !iszero(terminated_matrix[step, batch])
            cutoff = terminal || !iszero(truncated_matrix[step, batch])
            value = Float64(values_matrix[step, batch])
            reward = Float64(rewards_matrix[step, batch])
            bootstrap = 0.0
            if !terminal && !iszero(discount)
                bootstrap = Float64(discount) * Float64(next_matrix[step, batch])
            end
            trace = cutoff || iszero(trace_discount) ? 0.0 : trace_discount * running
            # Build the value target directly. Subtracting a large critic value
            # and adding it back can erase even an exactly representable reward.
            target = reward + (bootstrap + trace)
            running = target - value
            advantages[step, batch] = running
            returns[step, batch] = target
        end
    end
    if normalize && any(!iszero, valid_matrix)
        advantages = normalize_masked(advantages, valid_matrix)
    end
    return reshape(Float32.(advantages), size(rewards)), reshape(returns, size(rewards))
end

function _selected_logprobs(logits, actions_onehot)
    size(logits) == size(actions_onehot) || throw(DimensionMismatch(
        "one-hot actions must match logits",
    ))
    all(value -> isfinite(value) && 0 <= value <= 1, actions_onehot) || throw(ArgumentError(
        "one-hot actions must contain values in [0, 1]",
    ))
    column_sums = vec(sum(actions_onehot; dims = 1))
    all(total -> isapprox(total, 0; atol = 1.0f-5) || isapprox(total, 1; atol = 1.0f-5), column_sums) ||
        throw(ArgumentError("each action column must be one-hot or a masked zero column"))
    return sum(logsoftmax(logits; dims = 1) .* actions_onehot; dims = 1)
end

function ppo_objective(
    logits,
    actions_onehot,
    old_logprobs,
    advantages,
    values,
    old_values,
    returns,
    mask;
    clip_ratio::Real = 0.2,
    value_clip::Real = 0.2,
    value_coefficient::Real = 0.5,
    entropy_coefficient::Real = 0.01,
)
    selected = _selected_logprobs(logits, actions_onehot)
    expected_shape = size(selected)
    all(size(array) == expected_shape for array in (
        old_logprobs,
        advantages,
        values,
        old_values,
        returns,
        mask,
    )) || throw(DimensionMismatch("PPO tensors must match selected log-probability shape"))
    clip_ratio = _probability("clip_ratio", clip_ratio; open_lower = true)
    value_clip = _probability("value_clip", value_clip)
    value_coefficient >= 0 && isfinite(value_coefficient) || throw(ArgumentError(
        "value_coefficient must be finite and nonnegative",
    ))
    entropy_coefficient >= 0 && isfinite(entropy_coefficient) || throw(ArgumentError(
        "entropy_coefficient must be finite and nonnegative",
    ))
    log_ratio = selected .- old_logprobs
    ratio = exp.(clamp.(log_ratio, -20, 20))
    surrogate = min.(
        ratio .* advantages,
        clamp.(ratio, 1 - clip_ratio, 1 + clip_ratio) .* advantages,
    )
    policy_loss = -_masked_mean(surrogate, mask)
    clipped_values = old_values .+ clamp.(values .- old_values, -value_clip, value_clip)
    value_losses = max.((values .- returns) .^ 2, (clipped_values .- returns) .^ 2)
    value_loss = 0.5f0 * _masked_mean(value_losses, mask)
    all_logprobs = logsoftmax(logits; dims = 1)
    entropy_values = -sum(exp.(all_logprobs) .* all_logprobs; dims = 1)
    entropy = _masked_mean(entropy_values, mask)
    approximate_kl = _masked_mean(ratio .- log_ratio .- 1, mask)
    clip_fraction = _masked_mean(Float32.(abs.(ratio .- 1) .> clip_ratio), mask)
    loss = policy_loss + value_coefficient * value_loss - entropy_coefficient * entropy
    return (; loss, policy_loss, value_loss, entropy, approximate_kl, clip_fraction)
end

function group_advantages(rewards; epsilon::Real = 1.0f-8)
    isempty(rewards) && throw(ArgumentError("group rewards cannot be empty"))
    _check_finite("group rewards", rewards)
    epsilon > 0 || throw(ArgumentError("epsilon must be positive"))
    centered = rewards .- mean(rewards)
    scale = sqrt(mean(abs2, centered))
    return scale <= epsilon ? zero.(rewards) : centered ./ scale
end

function grpo_objective(
    new_logprobs,
    old_logprobs,
    reference_logprobs,
    advantages,
    mask;
    clip_ratio::Real = 0.2,
    kl_coefficient::Real = 0.04,
)
    size(new_logprobs) == size(old_logprobs) == size(reference_logprobs) ==
        size(advantages) == size(mask) || throw(DimensionMismatch(
        "GRPO inputs must have equal shapes",
    ))
    clip_ratio = _probability("clip_ratio", clip_ratio; open_lower = true)
    kl_coefficient >= 0 && isfinite(kl_coefficient) || throw(ArgumentError(
        "kl_coefficient must be finite and nonnegative",
    ))
    log_ratio = new_logprobs .- old_logprobs
    ratio = exp.(clamp.(log_ratio, -20, 20))
    surrogate = min.(
        ratio .* advantages,
        clamp.(ratio, 1 - clip_ratio, 1 + clip_ratio) .* advantages,
    )
    reference_ratio = reference_logprobs .- new_logprobs
    kl = exp.(clamp.(reference_ratio, -20, 20)) .- reference_ratio .- 1
    return -_masked_mean(surrogate, mask) + kl_coefficient * _masked_mean(kl, mask)
end

function sample_categorical(rng::AbstractRNG, probabilities::AbstractVector{<:Real})
    isempty(probabilities) && throw(ArgumentError("probabilities cannot be empty"))
    all(value -> isfinite(value) && value >= 0, probabilities) || throw(ArgumentError(
        "probabilities must be finite and nonnegative",
    ))
    largest_weight = maximum(probabilities)
    largest_weight > 0 || throw(ArgumentError("at least one probability must be positive"))
    # Same contract as the RL sampler: scale by the largest weight so finite
    # weights cannot overflow the total, and use a strict comparison so a zero
    # variate cannot select a leading zero-weight category.
    T = promote_type(Float64, typeof(float(largest_weight)))
    scale = T(largest_weight)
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
    # `sum` and the running total may round differently; never return zero mass.
    return last_positive
end

# -----------------------------------------------------------------------------
# Rainbow replay and C51
# -----------------------------------------------------------------------------

mutable struct SumTree
    capacity::Int
    values::Vector{Float32}
    size::Int
    next_index::Int
end

function SumTree(capacity::Integer)
    capacity = _positive_integer("capacity", capacity)
    ispow2(capacity) || throw(ArgumentError("capacity must be a power of two"))
    return SumTree(capacity, zeros(Float32, 2capacity - 1), 0, 1)
end

total_priority(tree::SumTree) = tree.values[1]

function _leaf_index(tree::SumTree, data_index::Integer)
    1 <= data_index <= tree.capacity || throw(BoundsError(1:tree.capacity, data_index))
    return tree.capacity + data_index - 1
end

function _set_leaf!(tree::SumTree, leaf_index::Integer, priority::Real)
    tree.capacity <= leaf_index <= length(tree.values) || throw(BoundsError(tree.values, leaf_index))
    priority >= 0 && isfinite(priority) || throw(ArgumentError(
        "priority must be finite and nonnegative",
    ))
    tree.values[leaf_index] = Float32(priority)
    index = leaf_index
    while index > 1
        parent = index ÷ 2
        left = 2parent
        tree.values[parent] = tree.values[left] + tree.values[left + 1]
        index = parent
    end
    return tree
end

function _add!(tree::SumTree, priority::Real)
    data_index = tree.next_index
    leaf_index = _leaf_index(tree, data_index)
    _set_leaf!(tree, leaf_index, priority)
    tree.next_index = mod1(tree.next_index + 1, tree.capacity)
    tree.size = min(tree.size + 1, tree.capacity)
    return leaf_index, data_index
end

function _sample_leaf(tree::SumTree, mass::Real)
    tree.size > 0 || throw(ArgumentError("cannot sample an empty tree"))
    total = total_priority(tree)
    total > 0 || throw(ArgumentError("tree has no positive priority"))
    0 <= mass < total || throw(ArgumentError("sample mass must be in [0, total_priority)"))
    index = 1
    while index < tree.capacity
        left = 2index
        if mass < tree.values[left]
            index = left
        else
            # Parent sums are rounded, so `mass - left` can reach the right sum and
            # walk into its empty (zero-priority, uninitialized) leaves.
            mass = min(mass - tree.values[left], prevfloat(tree.values[left + 1]))
            index = left + 1
        end
    end
    data_index = index - tree.capacity + 1
    data_index <= tree.size || throw(ErrorException("sampled an uninitialized replay leaf"))
    return index, data_index, tree.values[index]
end

struct ReplayTransition{S}
    state::S
    action::Int
    reward::Float32
    next_state::S
    terminated::Bool
    steps::Int
    bootstrap_discount::Float32
end

struct _OneStep{S}
    state::S
    action::Int
    reward::Float32
    next_state::S
    terminated::Bool
end

mutable struct PrioritizedNStepReplay{S,R<:AbstractRNG}
    tree::SumTree
    storage::Vector{ReplayTransition{S}}
    queue::Vector{_OneStep{S}}
    alpha::Float32
    beta::Float32
    beta_increment::Float32
    epsilon::Float32
    maximum_raw_priority::Float32
    steps::Int
    discount::Float32
    rng::R
end

function PrioritizedNStepReplay{S}(
    capacity::Integer;
    steps::Integer = 3,
    discount::Real = 0.99,
    alpha::Real = 0.6,
    beta::Real = 0.4,
    beta_increment::Real = 1.0f-5,
    epsilon::Real = 1.0f-5,
    rng::AbstractRNG = Random.default_rng(),
) where {S}
    capacity = _positive_integer("capacity", capacity)
    steps = _positive_integer("steps", steps)
    discount = _probability("discount", discount)
    alpha >= 0 && isfinite(alpha) || throw(ArgumentError("alpha must be nonnegative"))
    beta = _probability("beta", beta)
    beta_increment >= 0 && isfinite(beta_increment) || throw(ArgumentError(
        "beta_increment must be finite and nonnegative",
    ))
    epsilon = _finite_positive("epsilon", epsilon)
    storage = Vector{ReplayTransition{S}}(undef, capacity)
    return PrioritizedNStepReplay(
        SumTree(capacity),
        storage,
        _OneStep{S}[],
        Float32(alpha),
        beta,
        Float32(beta_increment),
        epsilon,
        1.0f0,
        steps,
        discount,
        rng,
    )
end

Base.length(replay::PrioritizedNStepReplay) = replay.tree.size
Base.isempty(replay::PrioritizedNStepReplay) = replay.tree.size == 0

function _aggregate(replay::PrioritizedNStepReplay)
    first_step = first(replay.queue)
    reward = 0.0f0
    last_step = first_step
    actual_steps = 0
    for step in Iterators.take(replay.queue, replay.steps)
        reward += replay.discount^actual_steps * step.reward
        actual_steps += 1
        last_step = step
        step.terminated && break
    end
    bootstrap_discount = last_step.terminated ? 0.0f0 : replay.discount^actual_steps
    return ReplayTransition(
        first_step.state,
        first_step.action,
        reward,
        last_step.next_state,
        last_step.terminated,
        actual_steps,
        bootstrap_discount,
    )
end

function _store!(replay::PrioritizedNStepReplay, transition)
    scaled_priority = replay.maximum_raw_priority^replay.alpha
    _, data_index = _add!(replay.tree, scaled_priority)
    replay.storage[data_index] = transition
    return replay
end

function Base.push!(
    replay::PrioritizedNStepReplay{S},
    state::S,
    action::Integer,
    reward::Real,
    next_state::S,
    terminated::Bool;
    truncated::Bool = false,
) where {S}
    action > 0 || throw(ArgumentError("action must be positive"))
    isfinite(reward) || throw(ArgumentError("reward must be finite"))
    push!(replay.queue, _OneStep(state, Int(action), Float32(reward), next_state, terminated))
    emitted = 0
    if length(replay.queue) >= replay.steps
        _store!(replay, _aggregate(replay))
        popfirst!(replay.queue)
        emitted += 1
    end
    if terminated || truncated
        while !isempty(replay.queue)
            _store!(replay, _aggregate(replay))
            popfirst!(replay.queue)
            emitted += 1
        end
    end
    return emitted
end

function sample_replay(replay::PrioritizedNStepReplay, batch_size::Integer)
    batch_size = _positive_integer("batch_size", batch_size)
    length(replay) >= batch_size || throw(ArgumentError("not enough replay samples"))
    replay.beta = min(1.0f0, replay.beta + replay.beta_increment)
    total = total_priority(replay.tree)
    segment = total / batch_size
    leaf_indices = Vector{Int}(undef, batch_size)
    data_indices = Vector{Int}(undef, batch_size)
    probabilities = Vector{Float32}(undef, batch_size)
    for sample in 1:batch_size
        mass = segment * ((sample - 1) + rand(replay.rng, Float32))
        mass = min(mass, prevfloat(total))
        leaf, data, priority = _sample_leaf(replay.tree, mass)
        leaf_indices[sample] = leaf
        data_indices[sample] = data
        probabilities[sample] = priority / total
    end
    weights = (length(replay) .* probabilities) .^ (-replay.beta)
    weights ./= maximum(weights)
    return replay.storage[data_indices], leaf_indices, weights
end

function update_priorities!(replay::PrioritizedNStepReplay, leaf_indices, errors)
    length(leaf_indices) == length(errors) || throw(DimensionMismatch(
        "leaf indices and errors must have equal lengths",
    ))
    for (leaf, error) in zip(leaf_indices, errors)
        isfinite(error) || throw(ArgumentError("priority errors must be finite"))
        raw_priority = Float32(abs(error) + replay.epsilon)
        _set_leaf!(replay.tree, leaf, raw_priority^replay.alpha)
        replay.maximum_raw_priority = max(replay.maximum_raw_priority, raw_priority)
    end
    return replay
end

function c51_projection(next_distribution, rewards, terminated, support; bootstrap_discounts)
    atoms, batch_size = size(next_distribution)
    atoms >= 2 || throw(ArgumentError("C51 requires at least two atoms"))
    length(rewards) == length(terminated) == length(bootstrap_discounts) == batch_size ||
        throw(DimensionMismatch("C51 batch inputs must have equal lengths"))
    length(support) == atoms || throw(DimensionMismatch("support must match atom count"))
    support_values = Float32.(support)
    all(isfinite, support_values) || throw(ArgumentError("support must be finite in Float32"))
    minimum_value, maximum_value = first(support_values), last(support_values)
    # Use the end-to-end spacing: the first gap alone carries the Float32 rounding
    # of two atoms, which then scales with the atom index in `location`.
    spacing = (maximum_value - minimum_value) / (atoms - 1)
    # Each stored atom is rounded by up to half an ulp of the largest magnitude, so
    # gaps of a uniform support differ by a few such ulps; a fixed 1e-6 tolerance
    # rejected common supports such as range(-20, 20; length = 51).
    tolerance = max(1.0f-6, 4 * eps(maximum(abs, support_values)))
    spacing > 0 && all(gap -> gap > 0 && abs(gap - spacing) <= tolerance, diff(support_values)) ||
        throw(ArgumentError("support must be strictly increasing and uniformly spaced"))
    all(value -> isfinite(value) && value >= 0, next_distribution) || throw(ArgumentError(
        "next distribution must be finite and nonnegative",
    ))
    all(value -> isfinite(value) && 0 <= value <= 1, bootstrap_discounts) || throw(ArgumentError(
        "bootstrap discounts must be finite and in [0, 1]",
    ))
    _check_finite("rewards", rewards)
    all(isapprox.(vec(sum(next_distribution; dims = 1)), 1; atol = 1.0f-4)) ||
        throw(ArgumentError("each distribution must sum to one"))
    projected = zeros(promote_type(eltype(next_distribution), Float32), atoms, batch_size)
    for batch in 1:batch_size, atom in 1:atoms
        discount = terminated[batch] ? 0.0f0 : Float32(bootstrap_discounts[batch])
        transformed = clamp(
            Float32(rewards[batch]) + discount * support_values[atom],
            minimum_value,
            maximum_value,
        )
        location = (transformed - minimum_value) / spacing
        lower = clamp(floor(Int, location) + 1, 1, atoms)
        upper = clamp(ceil(Int, location) + 1, 1, atoms)
        probability = next_distribution[atom, batch]
        if lower == upper
            projected[lower, batch] += probability
        else
            projected[lower, batch] += probability * (upper - 1 - location)
            projected[upper, batch] += probability * (location - lower + 1)
        end
    end
    return projected
end

function rainbow_objective(probabilities, actions, target_distributions; weights = nothing)
    ndims(probabilities) == 3 || throw(DimensionMismatch(
        "probabilities must have shape (atoms, actions, batch)",
    ))
    atoms, action_count, batch_size = size(probabilities)
    size(target_distributions) == (atoms, batch_size) || throw(DimensionMismatch(
        "target distributions must have shape (atoms, batch)",
    ))
    length(actions) == batch_size || throw(DimensionMismatch("actions must match batch size"))
    all(action -> 1 <= action <= action_count, actions) || throw(ArgumentError(
        "actions are outside the model action range",
    ))
    all(value -> isfinite(value) && value >= 0, probabilities) || throw(ArgumentError(
        "probabilities must be finite and nonnegative",
    ))
    all(isapprox.(sum(probabilities; dims = 1), 1; atol = 1.0f-4)) || throw(ArgumentError(
        "each predicted distribution must sum to one",
    ))
    all(value -> isfinite(value) && value >= 0, target_distributions) || throw(ArgumentError(
        "target distributions must be finite and nonnegative",
    ))
    all(isapprox.(vec(sum(target_distributions; dims = 1)), 1; atol = 1.0f-4)) ||
        throw(ArgumentError("each target distribution must sum to one"))
    selected = reduce(hcat, (
        probabilities[:, actions[batch], batch] for batch in 1:batch_size
    ))
    losses = vec(-sum(target_distributions .* log.(clamp.(selected, eps(Float32), 1)); dims = 1))
    if weights === nothing
        return (loss = mean(losses), priority_errors = losses)
    end
    length(weights) == batch_size || throw(DimensionMismatch("weights must match batch size"))
    sum(weights) > 0 || throw(ArgumentError("at least one weight must be positive"))
    return (loss = sum(weights .* losses) / sum(weights), priority_errors = losses)
end

# -----------------------------------------------------------------------------
# Qwen-style inference primitives
# -----------------------------------------------------------------------------

struct Qwen3Spec
    version::String
    vocabulary_size::Int
    context_length::Int
    embedding_dimension::Int
    heads::Int
    layers::Int
    hidden_dimension::Int
    head_dimension::Int
    key_value_groups::Int
    rope_base::Float32
end

const QWEN3_PRESETS = Dict(
    "0.6B" => (1024, 16, 28, 3072, 8),
    "1.7B" => (2048, 16, 28, 6144, 8),
    "4B" => (2560, 32, 36, 9728, 8),
    "8B" => (4096, 32, 36, 12288, 8),
    "14B" => (5120, 40, 40, 17408, 8),
    "32B" => (5120, 64, 64, 25600, 8),
)

function Qwen3Spec(version::AbstractString)
    haskey(QWEN3_PRESETS, version) || throw(ArgumentError("unknown Qwen3 version $version"))
    embedding, heads, layers, hidden, groups = QWEN3_PRESETS[String(version)]
    heads % groups == 0 || throw(ArgumentError("heads must be divisible by key-value groups"))
    return Qwen3Spec(String(version), 151_936, 40_960, embedding, heads, layers, hidden, 128, groups, 1.0f6)
end

function get_padded_size(sequence_length::Integer, context_length::Integer; minimum_block::Integer = 512)
    sequence_length = _positive_integer("sequence_length", sequence_length)
    context_length = _positive_integer("context_length", context_length)
    minimum_block = _positive_integer("minimum_block", minimum_block)
    sequence_length <= context_length || throw(ArgumentError(
        "sequence length exceeds context length",
    ))
    return min(max(minimum_block, nextpow(2, sequence_length)), context_length)
end

function pad_token_ids(
    token_ids::AbstractMatrix{T},
    padded_size::Integer,
    pad_token_id::Integer;
    next_token = nothing,
) where {T<:Integer}
    padded_size = _positive_integer("padded_size", padded_size)
    extra = next_token === nothing ? 0 : 1
    required = size(token_ids, 1) + extra
    required <= padded_size || throw(ArgumentError("tokens do not fit in padded_size"))
    if next_token !== nothing
        size(next_token) == (1, size(token_ids, 2)) || throw(DimensionMismatch(
            "next_token must have shape (1, batch)",
        ))
    end
    padded = fill(T(pad_token_id), padded_size, size(token_ids, 2))
    padded[1:size(token_ids, 1), :] .= token_ids
    next_token === nothing || (padded[size(token_ids, 1)+1, :] .= vec(next_token))
    return padded, padded_size - required
end

function rotary_cache(head_dimension::Integer, context_length::Integer; base::Real = 1.0f6, T::Type = Float32)
    head_dimension = _positive_integer("head_dimension", head_dimension)
    context_length = _positive_integer("context_length", context_length)
    iseven(head_dimension) || throw(ArgumentError("head_dimension must be even"))
    base > 1 && isfinite(base) || throw(ArgumentError("base must be finite and greater than one"))
    half = head_dimension ÷ 2
    inverse_frequencies = T.(base .^ (.-collect(0:(half-1)) ./ half))
    positions = T.(0:(context_length-1))
    angles = inverse_frequencies * positions'
    return cos.(angles), sin.(angles)
end

function apply_rope(values::AbstractArray{T,4}, cosine_cache, sine_cache; offset::Integer = 0) where {T}
    head_dimension, _, sequence_length, _ = size(values)
    iseven(head_dimension) || throw(ArgumentError("head dimension must be even"))
    offset >= 0 || throw(ArgumentError("offset must be nonnegative"))
    half = head_dimension ÷ 2
    size(cosine_cache, 1) == half || throw(DimensionMismatch("rotary cache head dimension mismatch"))
    offset + sequence_length <= size(cosine_cache, 2) || throw(BoundsError(
        cosine_cache,
        offset + sequence_length,
    ))
    cosines = reshape(
        view(cosine_cache, :, (offset+1):(offset+sequence_length)),
        half,
        1,
        sequence_length,
        1,
    )
    sines = reshape(
        view(sine_cache, :, (offset+1):(offset+sequence_length)),
        half,
        1,
        sequence_length,
        1,
    )
    first_half = view(values, 1:half, :, :, :)
    second_half = view(values, (half+1):head_dimension, :, :, :)
    return cat(
        first_half .* cosines .- second_half .* sines,
        second_half .* cosines .+ first_half .* sines;
        dims = 1,
    )
end

mutable struct KVCache{T,A<:AbstractArray{T,4}}
    keys::A
    values::A
    length::Int
end

function KVCache(
    ::Type{T},
    head_dimension::Integer,
    key_value_heads::Integer,
    context_length::Integer,
    batch_size::Integer,
) where {T}
    dimensions = map(
        pair -> _positive_integer(first(pair), last(pair)),
        (
            "head_dimension" => head_dimension,
            "key_value_heads" => key_value_heads,
            "context_length" => context_length,
            "batch_size" => batch_size,
        ),
    )
    keys = zeros(T, dimensions...)
    return KVCache(keys, similar(keys), 0)
end

function append_cache!(cache::KVCache, keys, values)
    size(keys) == size(values) || throw(DimensionMismatch("keys and values must match"))
    size(keys, 1) == size(cache.keys, 1) && size(keys, 2) == size(cache.keys, 2) &&
        size(keys, 4) == size(cache.keys, 4) || throw(DimensionMismatch(
        "cache append dimensions do not match",
    ))
    token_count = size(keys, 3)
    cache.length + token_count <= size(cache.keys, 3) || throw(ArgumentError(
        "KV cache capacity exceeded",
    ))
    destination = (cache.length+1):(cache.length+token_count)
    cache.keys[:, :, destination, :] .= keys
    cache.values[:, :, destination, :] .= values
    cache.length += token_count
    return cache
end

cached_keys(cache::KVCache) = view(cache.keys, :, :, 1:cache.length, :)
cached_values(cache::KVCache) = view(cache.values, :, :, 1:cache.length, :)

function reset!(cache::KVCache)
    cache.length = 0
    return cache
end

Base.@kwdef struct SamplingConfig
    temperature::Float32 = 1.0f0
    top_k::Int = 0
    top_p::Float32 = 1.0f0
    min_p::Float32 = 0.0f0
end

function _validate(config::SamplingConfig, vocabulary_size::Integer)
    config.temperature >= 0 && isfinite(config.temperature) || throw(ArgumentError(
        "temperature must be finite and nonnegative",
    ))
    config.top_k >= 0 || throw(ArgumentError("top_k must be nonnegative"))
    config.top_k <= vocabulary_size || throw(ArgumentError("top_k exceeds vocabulary size"))
    0 < config.top_p <= 1 || throw(ArgumentError("top_p must be in (0, 1]"))
    0 <= config.min_p <= 1 && isfinite(config.min_p) || throw(ArgumentError(
        "min_p must be in [0, 1]",
    ))
    return config
end

function sample_token(rng::AbstractRNG, logits::AbstractVector, config::SamplingConfig = SamplingConfig())
    isempty(logits) && throw(ArgumentError("logits cannot be empty"))
    _check_finite("logits", logits)
    _validate(config, length(logits))
    config.temperature == 0 && return argmax(logits)
    # Center first so a small positive temperature cannot overflow distinct
    # finite scores into indistinguishable infinities.
    scaled = Float64.(logits)
    scaled = (scaled .- maximum(scaled)) ./ config.temperature
    candidates = collect(eachindex(scaled))
    if config.top_k > 0 && config.top_k < length(candidates)
        candidates = partialsortperm(scaled, 1:config.top_k; rev = true)
    end
    candidate_logits = scaled[candidates]
    probabilities = exp.(candidate_logits .- maximum(candidate_logits))
    probabilities ./= sum(probabilities)
    if config.top_p < 1
        order = sortperm(probabilities; rev = true)
        cumulative = cumsum(probabilities[order])
        keep_count = max(1, something(findfirst(>=(config.top_p), cumulative), length(order)))
        keep = order[1:keep_count]
        candidates = candidates[keep]
        probabilities = probabilities[keep]
        probabilities ./= sum(probabilities)
    end
    if config.min_p > 0
        thresh = config.min_p * maximum(probabilities)
        keep = findall(p -> p >= thresh, probabilities)
        # Always retain the mode so the support cannot collapse.
        mode = argmax(probabilities)
        mode in keep || push!(keep, mode)
        candidates = candidates[keep]
        probabilities = probabilities[keep]
        probabilities ./= sum(probabilities)
    end
    return candidates[sample_categorical(rng, probabilities)]
end

end # module
