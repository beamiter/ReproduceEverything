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

"""Straight-path rectified-flow interpolation `x_t = (1-t) z0 + t x1`."""
function rf_interpolate(z0::AbstractArray, x1::AbstractArray, t::AbstractMatrix)
    size(z0) == size(x1) || throw(ArgumentError("z0 and x1 must share shape"))
    size(t, 1) == 1 || throw(ArgumentError("t must have shape (1, B)"))
    size(t, 2) == size(x1, 2) || throw(ArgumentError("t batch must match x1"))
    return (1 .- t) .* z0 .+ t .* x1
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

"""
    flow_matching_objective(v_hat, x1, z0, t; D=nothing, T=nothing, λ_smooth=0)

MSE between predicted velocity and `x1 - z0`, plus optional path smoothness on
`x1_hat = z0 + v_hat` (the term notebooks intended but often short-circuited).
"""
function flow_matching_objective(
    v_hat::AbstractMatrix,
    x1::AbstractMatrix,
    z0::AbstractMatrix,
    t::AbstractMatrix;
    D::Union{Nothing,Integer}=nothing,
    T::Union{Nothing,Integer}=nothing,
    λ_smooth::Real=0,
)
    isfinite(λ_smooth) && λ_smooth >= 0 ||
        throw(ArgumentError("λ_smooth must be finite and non-negative"))
    size(v_hat) == size(x1) == size(z0) || throw(ArgumentError("v_hat/x1/z0 shape mismatch"))
    v_star = rf_target_velocity(x1, z0)
    loss = mean((v_hat .- v_star) .^ 2)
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

Integrate a vector field callable `field(x, tmat)` from noise toward data over
`K` equal steps on `[0,1)`.  `method` is `:euler` (forward Euler), `:heun`
(trapezoidal predictor–corrector), `:midpoint` (explicit RK2), or `:rk4`
(classical fourth-order Runge–Kutta).
"""
function integrate_field(field, x0::AbstractMatrix; K::Integer=10, method::Symbol=:euler)
    K = Int(K)
    K < 1 && throw(ArgumentError("K must be positive"))
    method in (:euler, :heun, :midpoint, :rk4) ||
        throw(ArgumentError("method must be :euler, :heun, :midpoint, or :rk4"))
    x = copy(x0)
    T = eltype(x)
    dt = T(1) / K
    B = size(x, 2)
    for k in 0:(K - 1)
        t0 = T(k) / K
        tmat = fill(t0, 1, B)
        k1 = field(x, tmat)
        size(k1) == size(x) || throw(DimensionMismatch("field output must match state shape"))
        if method === :euler
            x = x .+ dt .* k1
        elseif method === :midpoint
            half = dt / T(2)
            mid = x .+ half .* k1
            tmat_m = fill(t0 + half, 1, B)
            k2 = field(mid, tmat_m)
            size(k2) == size(x) || throw(DimensionMismatch("field output must match state shape"))
            x = x .+ dt .* k2
        elseif method === :heun
            predictor = x .+ dt .* k1
            tmat1 = fill(t0 + dt, 1, B)
            k2 = field(predictor, tmat1)
            size(k2) == size(x) || throw(DimensionMismatch("field output must match state shape"))
            x = x .+ (dt / T(2)) .* (k1 .+ k2)
        else  # :rk4
            half = dt / T(2)
            t_half = t0 + half
            t_end = t0 + dt
            k2 = field(x .+ half .* k1, fill(t_half, 1, B))
            size(k2) == size(x) || throw(DimensionMismatch("field output must match state shape"))
            k3 = field(x .+ half .* k2, fill(t_half, 1, B))
            size(k3) == size(x) || throw(DimensionMismatch("field output must match state shape"))
            k4 = field(x .+ dt .* k3, fill(t_end, 1, B))
            size(k4) == size(x) || throw(DimensionMismatch("field output must match state shape"))
            x = x .+ (dt / T(6)) .* (k1 .+ T(2) .* k2 .+ T(2) .* k3 .+ k4)
        end
    end
    return x
end

euler_integrate_field(field, x0::AbstractMatrix; K::Integer=10) =
    integrate_field(field, x0; K=K, method=:euler)

heun_integrate_field(field, x0::AbstractMatrix; K::Integer=10) =
    integrate_field(field, x0; K=K, method=:heun)

midpoint_integrate_field(field, x0::AbstractMatrix; K::Integer=10) =
    integrate_field(field, x0; K=K, method=:midpoint)

rk4_integrate_field(field, x0::AbstractMatrix; K::Integer=10) =
    integrate_field(field, x0; K=K, method=:rk4)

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
"""
function rf_batch_sample(
    x1::AbstractMatrix;
    sigma::Real=1,
    rng::AbstractRNG=default_rng(),
    t_dist::Symbol=:uniform,
    logit_mean::Real=0,
    logit_std::Real=1,
)
    isfinite(sigma) && sigma > 0 || throw(ArgumentError("sigma must be finite and positive"))
    T = float(eltype(x1))
    scale = T(sigma)
    isfinite(scale) && scale > 0 || throw(ArgumentError("sigma must be finite and positive in the data type"))
    B = size(x1, 2)
    t = rf_sample_times(
        B;
        T = T,
        dist = t_dist,
        logit_mean = logit_mean,
        logit_std = logit_std,
        rng = rng,
    )
    z0 = scale .* randn(rng, T, size(x1)...)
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
    iseven(time_emb_dim) || throw(ArgumentError("time_emb_dim must be even"))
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

# `_adam_update!` runs in each layer's weight type. In Float16, ε = 1f-8 rounds
# to zero, so a zero gradient entry makes m̂ / (√v̂ + ε) = 0/0, and β2 = 0.9999
# rounds to one, so v̂ = 0/0: either way one step silently writes NaN weights.
function _check_adam_precision(model::FlowVectorField, β1, β2, ε)
    for (i, layer) in enumerate(model.layers)
        T = eltype(layer.W)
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

function _adam_update!(
    layer::DenseLayer,
    st::AdamLayerState,
    gW,
    gb,
    lr,
    β1::Float32,
    β2::Float32,
    ε::Float32,
    step::Int,
)
    T = eltype(layer.W)
    b1 = T(β1); b2 = T(β2); epsT = T(ε); lrT = T(lr)
    st.mW .= b1 .* st.mW .+ (1 - b1) .* gW
    st.vW .= b2 .* st.vW .+ (1 - b2) .* (gW .^ 2)
    st.mb .= b1 .* st.mb .+ (1 - b1) .* gb
    st.vb .= b2 .* st.vb .+ (1 - b2) .* (gb .^ 2)
    # Bias correction
    corr1 = 1 - b1^step
    corr2 = 1 - b2^step
    layer.W .-= lrT .* (st.mW ./ corr1) ./ (sqrt.(st.vW ./ corr2) .+ epsT)
    layer.b .-= lrT .* (st.mb ./ corr1) ./ (sqrt.(st.vb ./ corr2) .+ epsT)
    return nothing
end

"""
    rf_train_step!(model, x1, x0, xf; lr=1e-3, opt=nothing, …)

One optimizer step on `‖vθ - (x1 - z0)‖²` (+ optional smoothness).  Manual
backprop through `DenseLayer` with identity, swish, or tanh activations — no Flux/Zygote.
Other callable activations remain available for inference and are rejected before training updates.  Pass `opt::RFAdam`
for Adam, or omit for plain SGD.  Returns the scalar loss before the update.
"""
function rf_train_step!(
    model::FlowVectorField,
    x1::AbstractMatrix,
    x0::AbstractMatrix,
    xf::AbstractMatrix;
    lr::Real=1f-3,
    sigma::Real=1,
    λ_smooth::Real=0,
    D::Union{Nothing,Integer}=nothing,
    T::Union{Nothing,Integer}=nothing,
    opt::Union{Nothing,RFAdam}=nothing,
    rng::AbstractRNG=default_rng(),
)
    isfinite(lr) && lr > 0 || throw(ArgumentError("lr must be finite and positive"))
    isfinite(λ_smooth) && λ_smooth >= 0 ||
        throw(ArgumentError("λ_smooth must be finite and non-negative"))
    size(x1, 2) > 0 || throw(ArgumentError("training requires a nonempty batch"))
    # Validate all activations before the reverse pass can mutate later layers.
    # Arbitrary callables are valid for inference but need their own derivative.
    all(layer -> layer.σ in (identity, swish, tanh), model.layers) ||
        throw(ArgumentError("training supports identity, swish, and tanh activations"))
    for layer in model.layers, parameter in (layer.W, layer.b)
        rate = eltype(parameter)(lr)
        isfinite(rate) && rate > 0 ||
            throw(ArgumentError("lr must be finite and positive in every parameter type"))
    end
    if opt !== nothing
        _check_adam_shapes(model, opt)
        _adam_parameters(; β1=opt.β1, β2=opt.β2, ε=opt.ε)
        _check_adam_precision(model, opt.β1, opt.β2, opt.ε)
        0 <= opt.step < typemax(Int) ||
            throw(ArgumentError("Adam step must allow a nonnegative, nonoverflowing next step"))
    end
    z0, t, xt = rf_batch_sample(x1; sigma=sigma, rng=rng)
    t_emb = sinusoidal_time_embedding(t, model.time_emb_dim)
    h0 = vcat(xt, t_emb, x0, xf)

    # Forward, caching pre-activations and activations.
    preacts = Matrix[]
    acts = Matrix[h0]
    h = h0
    for layer in model.layers
        z = layer.W * h .+ layer.b
        push!(preacts, z)
        h = layer.σ.(z)
        push!(acts, h)
    end
    v_hat = h
    v_star = rf_target_velocity(x1, z0)
    diff = v_hat .- v_star
    loss = mean(diff .^ 2)

    # Differentiate the same objective that is reported to the caller.
    # This contribution must be accumulated before the optimizer updates.
    n = length(diff)
    δ = (eltype(diff)(2) / n) .* diff
    if λ_smooth > 0
        D === nothing && throw(ArgumentError("D required when λ_smooth > 0"))
        T === nothing && throw(ArgumentError("T required when λ_smooth > 0"))
        path = z0 .+ v_hat
        loss = loss + path_smoothness(path, D, T; λ=λ_smooth)
        _add_smoothness_gradient!(δ, path, Int(D), Int(T), λ_smooth)
    end

    if opt !== nothing
        opt.step += 1
    end

    # Backward through layers (last → first).
    for i in length(model.layers):-1:1
        layer = model.layers[i]
        z = preacts[i]
        x_in = acts[i]
        δz = δ .* _act_deriv.(Ref(layer.σ), z)
        gW = δz * x_in'
        gb = vec(sum(δz; dims=2))
        δ = layer.W' * δz
        if opt === nothing
            layer.W .-= eltype(layer.W)(lr) .* gW
            layer.b .-= eltype(layer.b)(lr) .* gb
        else
            _adam_update!(layer, opt.layers[i], gW, gb, lr, opt.β1, opt.β2, opt.ε, opt.step)
        end
    end

    return loss
end

"""
    rf_train!(model, x1, x0, xf; epochs=50, lr=1e-3, opt=nothing, …)

Repeated `rf_train_step!`.  Returns the vector of per-step losses.  Optional
`patience` stops early when the trailing mean no longer improves.  Pass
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
    if ema !== nothing
        (0 < ema_τ <= 1 && isfinite(ema_τ)) || throw(ArgumentError("ema_τ must be in (0, 1]"))
        # An incompatible EMA must fail before the online model takes a step.
        _check_flow_shapes(ema, model)
    end
    losses = Vector{float(eltype(x1))}(undef, 0)
    best = typemax(eltype(x1))
    stall = 0
    for e in 1:epochs
        ℓ = rf_train_step!(
            model, x1, x0, xf;
            lr=lr, sigma=sigma, λ_smooth=λ_smooth, D=D, T=T,
            opt=opt, rng=rng,
        )
        push!(losses, ℓ)
        if ema !== nothing
            polyak_update!(ema, model, ema_τ)
        end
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
    λ_smooth::Real=0,
    D::Union{Nothing,Integer}=nothing,
    T::Union{Nothing,Integer}=nothing,
    rng::AbstractRNG=default_rng(),
)
    z0, t, xt = rf_batch_sample(x1; sigma=sigma, rng=rng)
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
