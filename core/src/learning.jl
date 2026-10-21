module LearningHelpers

export sinusoidal_time_embedding

"""
    sinusoidal_time_embedding(t::AbstractMatrix, emb_dim::Int=32)

Encode a `1 × batch` matrix of times as `emb_dim × batch` sine/cosine
features. `emb_dim` must be a positive even integer. Frequencies use the
existing notebooks' Float32 convention; two features use the single frequency
1 instead of dividing by zero.

The frequency range is fused into the input broadcast, so no CPU frequency
array or CUDA type is required. Array broadcast and concatenation determine the
output device. This function has no package, device-initialization, or RNG side
effects.
"""
function sinusoidal_time_embedding(t::AbstractMatrix, emb_dim::Int=32)
    emb_dim >= 2 && iseven(emb_dim) ||
        throw(ArgumentError("emb_dim must be an even integer of at least 2"))
    size(t, 1) == 1 || throw(DimensionMismatch("t must have shape (1, batch)"))
    half_dim = emb_dim ÷ 2
    scale = log(10000.0f0) / max(half_dim - 1, 1)
    indices = reshape(0:(half_dim - 1), half_dim, 1)
    # Keep this broadcast fused: materializing frequencies first would allocate
    # a CPU array, which cannot be mixed with a GPU time matrix.
    args = @. exp(Float32(indices) * -scale) * t
    return vcat(sin.(args), cos.(args))
end

end # module LearningHelpers
