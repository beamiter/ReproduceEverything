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
    rf_batch_sample,
    DenseLayer,
    FlowVectorField,
    swish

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

"""Column-wise z-score; `std` floored by `eps` to avoid divide-by-zero."""
function normalize_features(x::AbstractMatrix; eps::Real=1f-6)
    eps > 0 || throw(ArgumentError("eps must be positive"))
    μ = mean(x; dims=2)
    σ = std(x; dims=2) .+ eltype(x)(eps)
    return (x .- μ) ./ σ, μ, σ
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
    λ >= 0 || throw(ArgumentError("λ must be non-negative"))
    B = size(x1_hat, 2)
    x = reshape(x1_hat, D, Tlen, B)
    xpos = @view x[1, :, :]
    ypos = @view x[2, :, :]
    ddx = xpos[3:end, :] .- 2 .* xpos[2:end-1, :] .+ xpos[1:end-2, :]
    ddy = ypos[3:end, :] .- 2 .* ypos[2:end-1, :] .+ ypos[1:end-2, :]
    return eltype(x1_hat)(λ) * (mean(ddx .^ 2) + mean(ddy .^ 2))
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
Euler integrate a vector field callable `field(x, tmat)` from noise toward data
over `K` equal steps on `[0,1)`.
"""
function euler_integrate_field(field, x0::AbstractMatrix; K::Integer=10)
    K = Int(K)
    K < 1 && throw(ArgumentError("K must be positive"))
    x = copy(x0)
    dt = eltype(x)(1) / K
    B = size(x, 2)
    for k in 0:(K - 1)
        tmat = fill(eltype(x)(k) / K, 1, B)
        x = x .+ dt .* field(x, tmat)
    end
    return x
end

"""Sample `(z0, t)` for a rectified-flow batch; returns `(z0, t, xt)`."""
function rf_batch_sample(
    x1::AbstractMatrix;
    sigma::Real=1,
    rng::AbstractRNG=default_rng(),
)
    sigma > 0 || throw(ArgumentError("sigma must be positive"))
    T = float(eltype(x1))
    B = size(x1, 2)
    t = rand(rng, T, 1, B)
    z0 = T(sigma) .* randn(rng, T, size(x1)...)
    xt = rf_interpolate(z0, x1, t)
    return z0, t, xt
end

export rf_batch_sample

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

end # module
