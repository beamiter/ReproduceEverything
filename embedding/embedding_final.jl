"""
    JuliaFunEmbedding

Sinusoidal time embeddings and a few activation demos (formerly the Pluto
notebook `time_embedding_demo.jl`).  `include` has no plot / `@show` side effects.
"""
module JuliaFunEmbedding

export
    sinusoidal_time_embedding,
    positional_embedding,
    relative_positional_embedding,
    time_frequencies,
    swish,
    silu,
    gelu,
    mish,
    softplus,
    leaky_relu,
    elu,
    softsign,
    hardtanh,
    relu

"""
Geometric frequency schedule used by the classic Transformer time / position
embedding: `freq[i] = base ^ (-i / (half_dim - 1))` for `i = 0…half_dim-1`,
with `half_dim = emb_dim ÷ 2`.  When `half_dim == 1` the single frequency is `1`.
"""
function time_frequencies(emb_dim::Integer; base::Real=10_000, T::Type{<:AbstractFloat}=Float32)
    emb_dim = Int(emb_dim)
    emb_dim < 2 && throw(ArgumentError("emb_dim must be >= 2"))
    iseven(emb_dim) || throw(ArgumentError("emb_dim must be even"))
    isfinite(base) && base > 1 || throw(ArgumentError("base must be finite and > 1"))
    b = T(base)
    isfinite(b) && b > one(T) || throw(ArgumentError("base must be finite and > 1 in the output type"))
    half = emb_dim ÷ 2
    if half == 1
        return T[one(T)]
    end
    scale = log(b) / T(half - 1)
    return exp.(T.(0:(half - 1)) .* -scale)
end

"""
    sinusoidal_time_embedding(t, emb_dim; base=10_000)

`t` is a matrix of shape `(1, N)` or a vector of length `N`.  Returns an
`(emb_dim, N)` matrix whose first half is `sin(freq .* t)` and second half is
`cos(freq .* t)`, matching the notebook layout.
"""
function sinusoidal_time_embedding(
    t::AbstractMatrix,
    emb_dim::Integer;
    base::Real=10_000,
)
    size(t, 1) == 1 || throw(ArgumentError("t must have shape (1, N)"))
    all(isfinite, t) || throw(ArgumentError("t must be finite"))
    T = float(eltype(t))
    T <: AbstractFloat || throw(ArgumentError("t must have a floating element type"))
    freqs = time_frequencies(emb_dim; base=base, T=T)  # (half,)
    # Broadcast: (half, 1) .* (1, N) → (half, N)
    args = reshape(freqs, :, 1) .* T.(t)
    return vcat(sin.(args), cos.(args))
end

function sinusoidal_time_embedding(t::AbstractVector, emb_dim::Integer; base::Real=10_000)
    return sinusoidal_time_embedding(reshape(t, 1, :), emb_dim; base=base)
end

"""
    positional_embedding(seq_len, emb_dim; base=10_000, T=Float32)

Classic Transformer absolute positions `0…seq_len-1` as an `(emb_dim, seq_len)`
matrix (same frequency schedule as `sinusoidal_time_embedding`).
"""
function positional_embedding(
    seq_len::Integer,
    emb_dim::Integer;
    base::Real=10_000,
    T::Type{<:AbstractFloat}=Float32,
)
    seq_len = Int(seq_len)
    seq_len < 1 && throw(ArgumentError("seq_len must be positive"))
    pos = T.(0:(seq_len - 1))
    return sinusoidal_time_embedding(pos, emb_dim; base=base)
end

"""
    relative_positional_embedding(seq_len, emb_dim; base=10_000, T=Float32)

Sinusoidal encodings of integer offsets `-(seq_len-1)…+(seq_len-1)` as an
`(emb_dim, 2·seq_len-1)` matrix.  Column `seq_len` is the zero-offset (identity)
embedding — useful for relative-attention bias tables.
"""
function relative_positional_embedding(
    seq_len::Integer,
    emb_dim::Integer;
    base::Real=10_000,
    T::Type{<:AbstractFloat}=Float32,
)
    seq_len = Int(seq_len)
    seq_len < 1 && throw(ArgumentError("seq_len must be positive"))
    offsets = T.(-(seq_len - 1):(seq_len - 1))
    return sinusoidal_time_embedding(offsets, emb_dim; base=base)
end

@inline swish(x::Real) = x * (1 / (1 + exp(-x)))
"""Alias for [`swish`](@ref) (SiLU = Sigmoid Linear Unit)."""
const silu = swish
"""
GELU with the tanh approximation (Hendrycks & Gimpel), matching common
Transformer FFNs without pulling in NNlib.
"""
@inline function gelu(x::Real)
    xf = float(x)
    return oftype(xf, 0.5) * xf * (1 + tanh(sqrt(oftype(xf, 2 / π)) * (xf + oftype(xf, 0.044715) * xf^3)))
end
"""
Mish activation `x · tanh(softplus(x))` (Misra 2019).  Softplus uses
`log1p(exp(x))` with a large-|x| branch for stability.
"""
@inline function mish(x::Real)
    xf = float(x)
    return oftype(xf, xf * tanh(softplus(xf)))
end
"""
Numerically stable softplus `log(1 + exp(x))`, evaluated without a positive
exponential so that low-precision floating-point inputs cannot overflow.
For compatibility, values above 20 use `x`, and values below -20 use `exp(x)`.
Integer inputs produce floating-point outputs.
"""
@inline function softplus(x::Real)
    xf = float(x)
    xf > oftype(xf, 20) && return xf
    xf < oftype(xf, -20) && return exp(xf)
    return max(xf, zero(xf)) + log1p(exp(-abs(xf)))
end
"""Leaky ReLU with negative slope `α` (default `0.01`)."""
@inline function leaky_relu(x::Real; α::Real = 0.01)
    xf = float(x)
    return oftype(xf, xf >= 0 ? xf : float(α) * xf)
end
"""
ELU `x` if `x ≥ 0` else `α·(exp(x) − 1)` (Clevert et al. 2016).  Default
`α = 1`.
"""
@inline function elu(x::Real; α::Real = 1)
    xf = float(x)
    af = float(α)
    return oftype(xf, xf >= 0 ? xf : af * expm1(xf))
end
"""Softsign `x / (1 + |x|)` — smooth, bounded alternative to `tanh`."""
@inline function softsign(x::Real)
    xf = float(x)
    return isinf(xf) ? sign(xf) : xf / (one(xf) + abs(xf))
end
"""Hardtanh clipped to `[lo, hi]` (default `[-1, 1]`)."""
@inline function hardtanh(x::Real; lo::Real = -1, hi::Real = 1)
    xf = float(x)
    return oftype(xf, clamp(xf, float(lo), float(hi)))
end
@inline relu(x::Real) = ifelse(x > 0, x, zero(x))

end # module
