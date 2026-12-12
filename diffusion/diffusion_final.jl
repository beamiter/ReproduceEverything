"""
    JuliaFunDiffusion

Pure rectified-flow / flow-matching kernels extracted from the Pluto notebooks
under `diffusion/`.  No Flux, CUDA, Plots, or training side effects — models are
any callable `m(xt, t, x0, xf)`.

Notable notebook defect closed here: `rectified_flow_gpu.jl` computed a
smoothness term but `return`ed the flow MSE *before* adding it, so `λ_smooth`
never affected training.  `flow_matching_objective` optionally includes it.
"""
module JuliaFunDiffusion

using Random: AbstractRNG, default_rng
using Statistics: mean, std

include(joinpath(@__DIR__, "..", "shared", "flow_steps.jl"))

# Prefer the shared embedding module when present.
const _EMBED_PATH = joinpath(@__DIR__, "..", "embedding", "embedding_final.jl")
if isfile(_EMBED_PATH) && !isdefined(Main, :JuliaFunEmbedding)
    include(_EMBED_PATH)
end

export
    sinusoidal_time_embedding,
    normalize_features,
    denormalize_features,
    traj_unflatten,
    rf_interpolate,
    rf_target_velocity,
    path_smoothness,
    flow_matching_objective,
    euler_integrate_field,
    heun_integrate_field,
    midpoint_integrate_field,
    rk4_integrate_field,
    integrate_field,
    adaptive_integrate_field,
    FlowIntegrationError,
    rf_batch_sample,
    rf_sample_times,
    DenseLayer,
    FlowVectorField,
    swish,
    rf_train_step!,
    rf_train!,
    rf_eval_loss,
    RFAdam,
    init_adam,
    init_adam!,
    copy_flow_field,
    polyak_update!,
    hard_update!

# Re-export / local fallback for time embedding.
if isdefined(@__MODULE__, :JuliaFunEmbedding) || isdefined(Main, :JuliaFunEmbedding)
    const _Emb = isdefined(@__MODULE__, :JuliaFunEmbedding) ? JuliaFunEmbedding : Main.JuliaFunEmbedding
    const sinusoidal_time_embedding = _Emb.sinusoidal_time_embedding
else
    function sinusoidal_time_embedding(t::AbstractMatrix, emb_dim::Integer; base::Real=10_000)
        emb_dim = Int(emb_dim)
        emb_dim < 2 && throw(ArgumentError("emb_dim must be >= 2"))
        iseven(emb_dim) || throw(ArgumentError("emb_dim must be even"))
        size(t, 1) == 1 || throw(ArgumentError("t must have shape (1, N)"))
        T = float(eltype(t))
        half = emb_dim ÷ 2
        freqs = if half == 1
            T[one(T)]
        else
            scale = log(T(base)) / T(half - 1)
            exp.(T.(0:(half - 1)) .* -scale)
        end
        args = reshape(freqs, :, 1) .* T.(t)
        return vcat(sin.(args), cos.(args))
    end
end

"""
Normalize each feature row across batch columns, using sample standard deviation
plus `eps`. A single observation has zero variance and normalizes to zero.
Integer inputs are promoted to floating point; complex inputs retain a complex
mean and a real standard deviation. Empty batches are rejected.
"""
function normalize_features(x::AbstractMatrix; eps::Real=1f-6)
    isfinite(eps) && eps > 0 || throw(ArgumentError("eps must be finite and positive"))
    size(x, 2) > 0 || throw(ArgumentError("batch must contain at least one observation"))
    all(isfinite, x) || throw(ArgumentError("features must be finite"))
    xf = eltype(x) <: Union{AbstractFloat,Complex{<:AbstractFloat}} ? x : float.(x)
    epsilon = typeof(real(zero(eltype(xf))))(eps)
    isfinite(epsilon) && epsilon > 0 || throw(ArgumentError("eps must be finite and positive in the output type"))
    μ = mean(xf; dims=2)
    σ = std(xf; dims=2, corrected=size(x, 2) > 1) .+ epsilon
    return (xf .- μ) ./ σ, μ, σ
end

function denormalize_features(x_norm::AbstractMatrix, μ::AbstractMatrix, σ::AbstractMatrix)
    size(μ, 1) == size(x_norm, 1) || throw(ArgumentError("mean rows must match features"))
    size(σ, 1) == size(x_norm, 1) || throw(ArgumentError("std rows must match features"))
    return x_norm .* σ .+ μ
end

"""Unflatten a normalized `[D*T]` (or `[D*T,1]`) vector into `[D,T]`."""
function traj_unflatten(x_flat_norm, traj_mean, traj_std; D::Integer, T::Integer)
    D = Int(D); Tlen = Int(T)
    D < 1 && throw(ArgumentError("D must be positive"))
    Tlen < 1 && throw(ArgumentError("T must be positive"))
    flat = vec(x_flat_norm) .* vec(traj_std) .+ vec(traj_mean)
    length(flat) == D * Tlen || throw(ArgumentError("flat length must equal D*T"))
    return reshape(flat, D, Tlen)
end

"""
Straight-path interpolation `x_t = (1-t) z0 + t x1`. The last state axis
is the batch. Pass one time per example as a vector or singleton rows.
"""
function rf_interpolate(z0::AbstractArray, x1::AbstractArray, t::AbstractArray)
    size(z0) == size(x1) || throw(ArgumentError("z0 and x1 must share shape"))
    grid = _flow_time_grid(t,size(x1);mismatch=ArgumentError)
    return (1 .- grid) .* z0 .+ grid .* x1
end

rf_target_velocity(x1, z0) = x1 .- z0

"""
Second-difference smoothness on the XY channels of a flattened trajectory batch
`x1_hat` with shape `[D*T, B]`.
"""
function path_smoothness(x1_hat::AbstractMatrix, D::Integer, T::Integer; λ::Real=1f-3)
    D = Int(D); Tlen = Int(T)
    D < 2 && throw(ArgumentError("D must be >= 2 for XY smoothness"))
    Tlen < 3 && throw(ArgumentError("T must be >= 3 for second differences"))
    size(x1_hat, 1) == D * Tlen || throw(ArgumentError("x1_hat rows must equal D*T"))
    isfinite(λ) && λ >= 0 || throw(ArgumentError("λ must be finite and non-negative"))
    B = size(x1_hat, 2)
    B > 0 || throw(ArgumentError("smoothness requires a nonempty batch"))
    weight = eltype(x1_hat)(λ)
    isfinite(weight) || throw(ArgumentError("λ must be finite in the data type"))
    x = reshape(x1_hat, D, Tlen, B)
    xpos = @view x[1, :, :]
    ypos = @view x[2, :, :]
    ddx = xpos[3:end, :] .- 2 .* xpos[2:end-1, :] .+ xpos[1:end-2, :]
    ddy = ypos[3:end, :] .- 2 .* ypos[2:end-1, :] .+ ypos[1:end-2, :]
    return weight * (mean(ddx .^ 2) + mean(ddy .^ 2))
end

function _add_smoothness_gradient!(gradient, path, D, Tlen, λ)
    B = size(path, 2)
    trajectory = reshape(path, D, Tlen, B)
    result = reshape(gradient, D, Tlen, B)
    scale = eltype(gradient)(λ) * (eltype(gradient)(2) / ((Tlen - 2) * B))
    for batch in 1:B, axis in 1:2, step in 1:(Tlen - 2)
        difference = trajectory[axis, step + 2, batch] -
                     2 * trajectory[axis, step + 1, batch] + trajectory[axis, step, batch]
        value = scale * difference
        result[axis, step, batch] += value
        result[axis, step + 1, batch] -= 2 * value
        result[axis, step + 2, batch] += value
    end
    return gradient
end

# A sum of squared residuals can overflow even when their mean fits.
# Keep the usual reduction and its rounding for ordinary finite data.
function _flow_mean_square(residual)
    loss = mean(residual .^ 2)
    if !isfinite(loss) && all(isfinite,residual)
        scale = maximum(abs,residual)
        iszero(scale) && return zero(loss)
        scaled = mean((residual ./ scale) .^ 2)
        return (scaled * scale) * scale
    end
    return loss
end

"""
    flow_matching_objective(v_hat, x1, z0, t; D=nothing, T=nothing, λ_smooth=0)

MSE between predicted velocity and `x1 - z0`, plus optional path smoothness on
`x1_hat = z0 + v_hat` (the term notebooks intended but often short-circuited).
"""
function flow_matching_objective(
    v_hat::AbstractMatrix,
    x1::AbstractMatrix,
    z0::AbstractMatrix,
    t::AbstractArray;
    D::Union{Nothing,Integer}=nothing,
    T::Union{Nothing,Integer}=nothing,
    λ_smooth::Real=0,
)
    isfinite(λ_smooth) && λ_smooth >= 0 ||
        throw(ArgumentError("λ_smooth must be finite and non-negative"))
    !isempty(x1) && size(v_hat) == size(x1) == size(z0) ||
        throw(ArgumentError("v_hat/x1/z0 must have the same nonempty shape"))
    _flow_time_grid(t,size(x1);mismatch=ArgumentError)
    all(isfinite,t) || throw(ArgumentError("time must be finite"))
    v_star = rf_target_velocity(x1, z0)
    loss = _flow_mean_square(v_hat .- v_star)
    if λ_smooth > 0
        D === nothing && throw(ArgumentError("D required when λ_smooth > 0"))
        T === nothing && throw(ArgumentError("T required when λ_smooth > 0"))
        x1_hat = z0 .+ v_hat
        loss = loss + path_smoothness(x1_hat, D, T; λ=λ_smooth)
    end
    return loss
end

"""
    integrate_field(field, x0; K=10, method=:euler)

Integrate a vector field callable `field(x, tmat)` over `K` equal steps from
time zero to one. Methods are `:euler`, `:heun` (explicit trapezoidal rule),
`:midpoint` (explicit RK2), and `:rk4` (classical fourth-order Runge–Kutta).
The field receives a read-only state and a row of times. It may reuse its
output storage. Float16 inputs are accumulated in Float32.
"""
function integrate_field(field, x0::AbstractMatrix; K::Integer=10, method::Symbol=:euler)
    matrix_field(x,t) = field(x,fill(t,1,size(x,2)))
    return _integrate_fixed_flow(matrix_field,x0,K,method)
end

euler_integrate_field(field, x0::AbstractMatrix; K::Integer=10) =
    integrate_field(field, x0; K=K, method=:euler)

heun_integrate_field(field, x0::AbstractMatrix; K::Integer=10) =
    integrate_field(field, x0; K=K, method=:heun)

midpoint_integrate_field(field, x0::AbstractMatrix; K::Integer=10) =
    integrate_field(field, x0; K=K, method=:midpoint)

rk4_integrate_field(field, x0::AbstractMatrix; K::Integer=10) =
    integrate_field(field, x0; K=K, method=:rk4)

include("adaptive.jl")

"""
    rf_sample_times(B; T=Float32, dist=:uniform, logit_mean=0, logit_std=1, rng=…)

Draw a `(1, B)` rectified-flow time batch.  `dist=:uniform` samples `U(0,1)`;
`dist=:logit_normal` samples `σ(m + s·ε)` with `ε∼N(0,1)` (Esser / SD3-style
logit-normal schedule — denser near mid-times when `m≈0`).
"""
function rf_sample_times(
    B::Integer;
    T::Type{<:AbstractFloat} = Float32,
    dist::Symbol = :uniform,
    logit_mean::Real = 0,
    logit_std::Real = 1,
    rng::AbstractRNG = default_rng(),
)
    B = Int(B)
    B >= 0 || throw(ArgumentError("B must be nonnegative"))
    dist in (:uniform, :logit_normal) ||
        throw(ArgumentError("dist must be :uniform or :logit_normal"))
    if dist === :uniform
        return rand(rng, T, 1, B)
    end
    s = T(logit_std)
    s > 0 && isfinite(s) || throw(ArgumentError("logit_std must be finite and positive"))
    m = T(logit_mean)
    isfinite(m) || throw(ArgumentError("logit_mean must be finite"))
    u = m .+ s .* randn(rng, T, 1, B)
    return T(1) ./ (T(1) .+ exp.(-u))
end

"""Sample `(z0, t)` for a rectified-flow batch; returns `(z0, t, xt)`.

`t_dist` forwards to [`rf_sample_times`](@ref) (`:uniform` or `:logit_normal`).
Supply `noise` (before scaling by sigma), `times` in [0,1], or both to
replace those draws. Specifying both leaves the RNG untouched.
"""
function rf_batch_sample(
    x1::AbstractMatrix;
    sigma::Real=1,
    rng::AbstractRNG=default_rng(),
    t_dist::Symbol=:uniform,
    logit_mean::Real=0,
    logit_std::Real=1,
    noise::Union{Nothing,AbstractMatrix}=nothing,
    times::Union{Nothing,AbstractArray}=nothing,
)
    isfinite(sigma) && sigma > 0 || throw(ArgumentError("sigma must be finite and positive"))
    T = float(eltype(x1))
    scale = T(sigma)
    isfinite(scale) && scale > 0 || throw(ArgumentError("sigma must be finite and positive in the data type"))
    B = size(x1, 2)
    if noise !== nothing
        size(noise) == size(x1) && eltype(noise) <: Real && all(isfinite, noise) ||
            throw(ArgumentError("noise must be finite and match the data shape"))
    end
    if times !== nothing
        times = _flow_time_grid(times,size(x1);mismatch=ArgumentError)
        all(x -> 0<=x<=1, times) || throw(ArgumentError("times must be in [0,1]"))
    end
    fixed_noise = noise === nothing ? nothing : scale .* T.(noise)
    fixed_noise === nothing || all(isfinite, fixed_noise) ||
        throw(ArgumentError("scaled noise must be finite in the data type"))
    t = times === nothing ?
        rf_sample_times(B; T, dist=t_dist, logit_mean, logit_std, rng) : T.(times)
    z0 = fixed_noise === nothing ? scale .* randn(rng,T,size(x1)...) : fixed_noise
    all(isfinite,z0) || throw(OverflowError("non-finite sampled noise"))
    xt = rf_interpolate(z0, x1, t)
    return z0, t, xt
end

@inline swish(x::Real) = x * (1 / (1 + exp(-x)))

"""Minimal dense layer `(W, b, σ)` — Flux-free stand-in for notebook `Dense`."""
struct DenseLayer{TW<:AbstractMatrix,Tb<:AbstractVector,F}
    W::TW
    b::Tb
    σ::F
end

function DenseLayer(in_dim::Integer, out_dim::Integer, σ=swish; rng::AbstractRNG=default_rng(),
                    T::Type{<:AbstractFloat}=Float32)
    in_dim = Int(in_dim); out_dim = Int(out_dim)
    in_dim < 1 && throw(ArgumentError("in_dim must be positive"))
    out_dim < 1 && throw(ArgumentError("out_dim must be positive"))
    # Xavier-ish scale
    s = sqrt(T(2) / T(in_dim + out_dim))
    W = s .* randn(rng, T, out_dim, in_dim)
    b = zeros(T, out_dim)
    return DenseLayer(W, b, σ)
end

function (m::DenseLayer)(x::AbstractMatrix)
    size(x, 1) == size(m.W, 2) || throw(ArgumentError("DenseLayer input rows mismatch"))
    return m.σ.(m.W * x .+ m.b)
end

"""
Notebook-compatible conditioned vector field without Flux:

`vθ(xt, t, x0, xf) = MLP([xt; time_emb(t); x0; xf])`.
"""
struct FlowVectorField{L<:Tuple}
    time_emb_dim::Int
    layers::L
end

function FlowVectorField(
    traj_dim::Integer,
    cond_dim::Integer;
    hidden_dim::Integer=64,
    time_emb_dim::Integer=32,
    n_hidden::Integer=2,
    rng::AbstractRNG=default_rng(),
    T::Type{<:AbstractFloat}=Float32,
)
    traj_dim = Int(traj_dim); cond_dim = Int(cond_dim)
    hidden_dim = Int(hidden_dim); time_emb_dim = Int(time_emb_dim); n_hidden = Int(n_hidden)
    traj_dim < 1 && throw(ArgumentError("traj_dim must be positive"))
    cond_dim < 1 && throw(ArgumentError("cond_dim must be positive"))
    n_hidden < 1 && throw(ArgumentError("n_hidden must be positive"))
    time_emb_dim >= 2 && iseven(time_emb_dim) ||
        throw(ArgumentError("time_emb_dim must be positive and even"))
    input_dim = traj_dim + time_emb_dim + 2 * cond_dim
    layers = DenseLayer[]
    push!(layers, DenseLayer(input_dim, hidden_dim, swish; rng=rng, T=T))
    for _ in 1:(n_hidden - 1)
        push!(layers, DenseLayer(hidden_dim, hidden_dim, swish; rng=rng, T=T))
    end
    push!(layers, DenseLayer(hidden_dim, traj_dim, identity; rng=rng, T=T))
    return FlowVectorField(time_emb_dim, Tuple(layers))
end

function (m::FlowVectorField)(xt::AbstractMatrix, t::AbstractMatrix, x0::AbstractMatrix, xf::AbstractMatrix)
    size(t, 2) == size(xt, 2) == size(x0, 2) == size(xf, 2) ||
        throw(ArgumentError("batch sizes must match"))
    t_emb = sinusoidal_time_embedding(t, m.time_emb_dim)
    h = vcat(xt, t_emb, x0, xf)
    for layer in m.layers
        h = layer(h)
    end
    return h
end

@inline _sigmoid(x::Real) = 1 / (1 + exp(-x))
@inline _swish_deriv(x::Real) = (s = _sigmoid(x); s + x * s * (1 - s))
@inline _act_deriv(::typeof(identity), z) = one(z)
@inline _act_deriv(::typeof(swish), z) = _swish_deriv(z)
@inline _act_deriv(::typeof(tanh), z) = one(z) - tanh(z)^2
@inline _act_deriv(σ, z) = throw(ArgumentError("training supports identity, swish, and tanh activations"))

"""Per-layer first/second moment buffers for Adam."""
struct AdamLayerState{TW<:AbstractMatrix,Tb<:AbstractVector}
    mW::TW
    vW::TW
    mb::Tb
    vb::Tb
end

"""
Mutable Adam state for a [`FlowVectorField`](@ref).  Construct with
[`init_adam`](@ref) / [`init_adam!`](@ref).
"""
mutable struct RFAdam{L<:Tuple}
    layers::L
    β1::Float32
    β2::Float32
    ε::Float32
    step::Int
end

function _adam_parameters(;
    β1::Real = 0.9f0,
    β2::Real = 0.999f0,
    ε::Real = 1.0f-8,
)
    (0 <= β1 < 1 && isfinite(β1)) || throw(ArgumentError("β1 must be in [0, 1)"))
    (0 <= β2 < 1 && isfinite(β2)) || throw(ArgumentError("β2 must be in [0, 1)"))
    ε > 0 && isfinite(ε) || throw(ArgumentError("ε must be finite and positive"))
    b1, b2, epsilon = Float32(β1), Float32(β2), Float32(ε)
    0 <= b1 < 1 && 0 <= b2 < 1 ||
        throw(ArgumentError("Adam decay rates must remain below one in Float32 storage"))
    epsilon > 0 && isfinite(epsilon) ||
        throw(ArgumentError("ε must be finite and positive in Float32 storage"))
    return b1, b2, epsilon
end

# The optimizer works in each parameter type. In Float16, ε = 1f-8 rounds
# to zero, so a zero gradient entry makes m̂ / (√v̂ + ε) = 0/0, and β2 = 0.9999
# rounds to one, so v̂ = 0/0: either way one step silently writes NaN weights.
function _check_adam_precision(model::FlowVectorField, β1, β2, ε)
    for (i, layer) in enumerate(model.layers), parameter in (layer.W,layer.b)
        T = eltype(parameter)
        T <: AbstractFloat || continue
        0 <= T(β1) < 1 && 0 <= T(β2) < 1 || throw(ArgumentError(
            "Adam decay rates must remain below one in the $T weights of layer $i"))
        isfinite(T(ε)) && T(ε) > 0 || throw(ArgumentError(
            "Adam ε must remain finite and positive in the $T weights of layer $i"))
    end
    return nothing
end

"""Allocate zeroed Adam moments matching `model` weights."""
function init_adam(model::FlowVectorField; kwargs...)
    b1, b2, epsilon = _adam_parameters(; kwargs...)
    _check_adam_precision(model, b1, b2, epsilon)
    states = ntuple(length(model.layers)) do i
        layer = model.layers[i]
        AdamLayerState(zero(layer.W), zero(layer.W), zero(layer.b), zero(layer.b))
    end
    return RFAdam(states, b1, b2, epsilon, 0)
end

function _check_adam_shapes(model::FlowVectorField, opt::RFAdam)
    length(opt.layers) == length(model.layers) ||
        throw(ArgumentError("Adam state / model layer count mismatch"))
    for i in eachindex(opt.layers)
        state, layer = opt.layers[i], model.layers[i]
        size(state.mW) == size(layer.W) && size(state.vW) == size(layer.W) ||
            throw(ArgumentError("Adam state / model weight shape mismatch at layer $i"))
        size(state.mb) == size(layer.b) && size(state.vb) == size(layer.b) ||
            throw(ArgumentError("Adam state / model bias shape mismatch at layer $i"))
        all(array -> eltype(array) <: AbstractFloat,
            (state.mW, state.vW, state.mb, state.vb)) ||
            throw(ArgumentError("Adam moments must use floating-point storage at layer $i"))
    end
    return nothing
end

"""Reset moments and step counter in-place (or allocate if `opt === nothing`)."""
function init_adam!(model::FlowVectorField, opt::Union{Nothing,RFAdam} = nothing; kwargs...)
    opt === nothing && return init_adam(model; kwargs...)
    b1, b2, epsilon = _adam_parameters(; kwargs...)
    _check_adam_precision(model, b1, b2, epsilon)
    # Check every state array before resetting any moments. Do not allocate an
    # entire fresh optimizer merely to recover its scalar hyperparameters.
    _check_adam_shapes(model, opt)
    _flow_buffers(model,opt,nothing)
    for i in eachindex(opt.layers)
        opt.layers[i].mW .= 0
        opt.layers[i].vW .= 0
        opt.layers[i].mb .= 0
        opt.layers[i].vb .= 0
    end
    opt.β1 = b1
    opt.β2 = b2
    opt.ε = epsilon
    opt.step = 0
    return opt
end

include("training_update.jl")

"""
    rf_train_step!(model, x1, x0, xf; lr=1e-3, opt=nothing, …)

One optimizer step on `‖vθ - (x1 - z0)‖²` (+ optional smoothness).  Manual
backprop through `DenseLayer` with identity, swish, or tanh activations — no Flux/Zygote.
Other callable activations remain available for inference and are rejected before training updates.  Pass `opt::RFAdam`
for Adam, or omit for plain SGD. Returns the scalar loss before the update.
Optional `max_grad_norm` bounds the global L2 norm before optimizer moments.
All candidate weights, moments and optional EMA values must be finite in
their destination types before any are copied back. A numerical failure
after sampling may advance the RNG. For replay, supply `noise` and `times`
as in [`rf_batch_sample`](@ref).
"""
function rf_train_step!(
    model::FlowVectorField,
    x1::AbstractMatrix,
    x0::AbstractMatrix,
    xf::AbstractMatrix;
    lr::Real=1f-3,
    sigma::Real=1,
    t_dist::Symbol=:uniform,
    logit_mean::Real=0,
    logit_std::Real=1,
    noise::Union{Nothing,AbstractMatrix}=nothing,
    times::Union{Nothing,AbstractArray}=nothing,
    max_grad_norm::Union{Nothing,Real}=nothing,
    ema::Union{Nothing,FlowVectorField}=nothing,
    ema_τ::Real=0.01,
    λ_smooth::Real=0,
    D::Union{Nothing,Integer}=nothing,
    T::Union{Nothing,Integer}=nothing,
    opt::Union{Nothing,RFAdam}=nothing,
    rng::AbstractRNG=default_rng(),
)
    isfinite(lr) && lr > 0 || throw(ArgumentError("lr must be finite and positive"))
    _check_training_batch(model,x1,x0,xf,D,T,λ_smooth)
    max_grad_norm === nothing || (isfinite(max_grad_norm) && max_grad_norm > 0) ||
        throw(ArgumentError("max_grad_norm must be finite and positive"))
    # Validate all activations before the reverse pass can mutate later layers.
    # Arbitrary callables are valid for inference but need their own derivative.
    all(layer -> layer.σ in (identity, swish, tanh), model.layers) ||
        throw(ArgumentError("training supports identity, swish, and tanh activations"))
    for layer in model.layers, parameter in (layer.W, layer.b)
        rate = eltype(parameter)(lr)
        isfinite(rate) && rate > 0 ||
            throw(ArgumentError("lr must be finite and positive in every parameter type"))
    end
    _check_flow_optimizer(model, opt, ema, ema_τ)
    z0, t, xt = rf_batch_sample(x1; sigma, rng, t_dist, logit_mean, logit_std, noise, times)
    t_emb = sinusoidal_time_embedding(t, model.time_emb_dim)
    h0 = vcat(xt, t_emb, x0, xf)

    # Forward, caching pre-activations and activations.
    preacts = Matrix[]
    acts = Matrix[h0]
    h = h0
    for layer in model.layers
        z = layer.W * h .+ layer.b
        all(isfinite,z) || throw(OverflowError("non-finite flow activation"))
        push!(preacts, z)
        h = layer.σ.(z)
        push!(acts, h)
    end
    v_hat = h
    v_star = rf_target_velocity(x1, z0)
    diff = v_hat .- v_star
    loss = _flow_mean_square(diff)

    # Differentiate the same objective that is reported to the caller.
    # This contribution must be accumulated before the optimizer updates.
    n = length(diff)
    δ = (eltype(diff)(2) / n) .* diff
    if λ_smooth > 0
        path = z0 .+ v_hat
        loss = loss + path_smoothness(path, D, T; λ=λ_smooth)
        _add_smoothness_gradient!(δ, path, Int(D), Int(T), λ_smooth)
    end

    isfinite(loss) || throw(OverflowError("non-finite flow loss"))
    gradients = Vector{Tuple{Matrix,Vector}}(undef,length(model.layers))
    for i in reverse(eachindex(model.layers))
        layer = model.layers[i]
        δz = δ .* _act_deriv.(Ref(layer.σ), preacts[i])
        gradients[i] = (δz * acts[i]', vec(sum(δz;dims=2)))
        i > 1 && (δ = layer.W' * δz)
    end
    _clip_flow_gradients!(gradients, max_grad_norm)
    _apply_flow_gradients!(model, gradients, lr, opt, ema, ema_τ)
    return loss
end

"""
    rf_train!(model, x1, x0, xf; epochs=50, lr=1e-3, opt=nothing, …)

Repeated `rf_train_step!`.  Returns the vector of per-step losses.  Optional
`patience` stops after that many consecutive losses without improvement.  Pass
`opt::RFAdam` for Adam (see [`init_adam`](@ref)).  Optional `ema` receives a
Polyak update with rate `ema_τ` after each step.
"""
function rf_train!(
    model::FlowVectorField,
    x1::AbstractMatrix,
    x0::AbstractMatrix,
    xf::AbstractMatrix;
    epochs::Integer=50,
    lr::Real=1f-3,
    sigma::Real=1,
    t_dist::Symbol=:uniform,
    logit_mean::Real=0,
    logit_std::Real=1,
    noise::Union{Nothing,AbstractMatrix}=nothing,
    times::Union{Nothing,AbstractArray}=nothing,
    max_grad_norm::Union{Nothing,Real}=nothing,
    λ_smooth::Real=0,
    D::Union{Nothing,Integer}=nothing,
    T::Union{Nothing,Integer}=nothing,
    patience::Integer=0,
    opt::Union{Nothing,RFAdam}=nothing,
    ema::Union{Nothing,FlowVectorField}=nothing,
    ema_τ::Real=0.01,
    rng::AbstractRNG=default_rng(),
)
    epochs = Int(epochs)
    patience = Int(patience)
    epochs < 1 && throw(ArgumentError("epochs must be positive"))
    patience < 0 && throw(ArgumentError("patience must be non-negative"))
    S = promote_type(float(eltype(x1)), eltype(x0), eltype(xf))
    for layer in model.layers
        S = promote_type(S, eltype(layer.W), eltype(layer.b))
    end
    losses = S[]
    best = Inf
    stall = 0
    for e in 1:epochs
        ℓ = rf_train_step!(
            model, x1, x0, xf;
            lr, sigma, λ_smooth, D, T, opt, rng, ema, ema_τ, max_grad_norm,
            t_dist, logit_mean, logit_std, noise, times,
        )
        push!(losses, ℓ)
        if patience > 0
            if ℓ + eps(typeof(ℓ)) < best
                best = ℓ
                stall = 0
            else
                stall += 1
                stall >= patience && break
            end
        end
    end
    return losses
end

"""
    rf_eval_loss(model, x1, x0, xf; sigma=1, λ_smooth=0, …) -> loss

Forward-only flow-matching loss (no parameter update).  Useful for monitoring
an EMA target via [`polyak_update!`](@ref) without touching the online weights.
"""
function rf_eval_loss(
    model::FlowVectorField,
    x1::AbstractMatrix,
    x0::AbstractMatrix,
    xf::AbstractMatrix;
    sigma::Real=1,
    t_dist::Symbol=:uniform,
    logit_mean::Real=0,
    logit_std::Real=1,
    noise::Union{Nothing,AbstractMatrix}=nothing,
    times::Union{Nothing,AbstractArray}=nothing,
    λ_smooth::Real=0,
    D::Union{Nothing,Integer}=nothing,
    T::Union{Nothing,Integer}=nothing,
    rng::AbstractRNG=default_rng(),
)
    _check_training_batch(model,x1,x0,xf,D,T,λ_smooth)
    z0, t, xt = rf_batch_sample(x1; sigma, rng, t_dist, logit_mean, logit_std, noise, times)
    v_hat = model(xt, t, x0, xf)
    return flow_matching_objective(v_hat, x1, z0, t; D=D, T=T, λ_smooth=λ_smooth)
end

"""Deep-copy a [`FlowVectorField`](@ref) (independent weight storage)."""
function copy_flow_field(model::FlowVectorField)
    layers = ntuple(length(model.layers)) do i
        layer = model.layers[i]
        DenseLayer(copy(layer.W), copy(layer.b), layer.σ)
    end
    return FlowVectorField(model.time_emb_dim, layers)
end

function _check_flow_shapes(target::FlowVectorField, source::FlowVectorField)
    length(target.layers) == length(source.layers) ||
        throw(ArgumentError("target/source layer count mismatch"))
    target.time_emb_dim == source.time_emb_dim ||
        throw(ArgumentError("target/source time_emb_dim mismatch"))
    for i in eachindex(target.layers)
        tw, sw = target.layers[i], source.layers[i]
        size(tw.W) == size(sw.W) || throw(ArgumentError("weight shape mismatch at layer $i"))
        size(tw.b) == size(sw.b) || throw(ArgumentError("bias shape mismatch at layer $i"))
    end
    return nothing
end

"""
Polyak / EMA update: `target ← (1-τ)·target + τ·source` for matching
`FlowVectorField` architectures.  `τ = 1` hard-copies source into target.
"""
function polyak_update!(target::FlowVectorField, source::FlowVectorField, τ::Real)
    (0 < τ <= 1 && isfinite(τ)) || throw(ArgumentError("τ must be in (0, 1]"))
    _check_flow_shapes(target, source)
    τT = float(τ)
    for i in eachindex(target.layers)
        tw, sw = target.layers[i], source.layers[i]
        if τ == 1
            # A hard copy must replace even NaN/Inf targets; 0*target + source
            # would retain NaNs instead of performing the promised overwrite.
            copyto!(tw.W, sw.W)
            copyto!(tw.b, sw.b)
        else
            tw.W .= (1 - τT) .* tw.W .+ τT .* sw.W
            tw.b .= (1 - τT) .* tw.b .+ τT .* sw.b
        end
    end
    return target
end

"""Hard-copy source weights into target (`polyak_update!(…, 1)`)."""
hard_update!(target::FlowVectorField, source::FlowVectorField) =
    polyak_update!(target, source, 1)

end # module
