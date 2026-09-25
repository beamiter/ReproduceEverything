"""
    JuliaFunEmbedding

Sinusoidal time embeddings and a few activation demos extracted from the Pluto
notebook `time_embedding_demo.jl`.  `include` has no plot / `@show` side effects.
"""
module JuliaFunEmbedding

export
    sinusoidal_time_embedding,
    positional_embedding,
    time_frequencies,
    swish,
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
    base > 1 || throw(ArgumentError("base must be > 1"))
    half = emb_dim ÷ 2
    if half == 1
        return T[one(T)]
    end
    b = T(base)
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

@inline swish(x::Real) = x * (1 / (1 + exp(-x)))
@inline relu(x::Real) = ifelse(x > 0, x, zero(x))

end # module
