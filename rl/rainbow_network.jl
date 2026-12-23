"""
    RainbowNetwork(input_dim, n_actions, n_atoms; hidden_dim=128, rng=Random.default_rng(), sigma=0.5)

A dense feature extractor and two factorized NoisyNet heads. Input may be
one feature vector or a features × batch matrix. The output is unnormalized
C51 logits of shape (atoms, actions, batch), even for one state. Use
`softmax(logits; dims=1)` for probabilities. Noise is held until
[`reset_noise!`](@ref); disable it with `enable_noise!(model, false)` for evaluation.
"""
struct RainbowNetwork{F,V,A}
    features::F
    value::V
    advantage::A
end

Flux.@layer RainbowNetwork

function RainbowNetwork(input_dim::Integer, n_actions::Integer, n_atoms::Integer;
                        hidden_dim::Integer=128, rng::AbstractRNG=Random.default_rng(),
                        sigma::Real=0.5)
    inputs = _positive_integer("input_dim", input_dim)
    actions = _positive_integer("n_actions", n_actions)
    atoms = _positive_integer("n_atoms", n_atoms)
    hidden = _positive_integer("hidden_dim", hidden_dim)
    atoms >= 2 || throw(ArgumentError("C51 requires at least two atoms"))
    actions <= typemax(Int) ÷ atoms || throw(ArgumentError("too many action logits"))
    σ = _positive_f32("sigma", sigma)
    Float32(σ / sqrt(max(hidden, atoms * actions))) > 0 ||
        throw(ArgumentError("noise scale underflows Float32"))
    features = Flux.Dense(inputs => hidden, Flux.relu; init=Flux.glorot_uniform(rng))
    head(width) = Flux.Chain(NoisyDense(hidden, hidden, Flux.relu; sigma=σ, rng),
                             NoisyDense(hidden, width; sigma=σ, rng))
    return RainbowNetwork(features, head(atoms), head(atoms * actions))
end

function (model::RainbowNetwork)(states)
    states isa AbstractVecOrMat{<:Real} && !isempty(states) ||
        throw(DimensionMismatch("expected a feature vector or a nonempty feature matrix"))
    x = model.features(reshape(states, size(states,1), :))
    value = model.value(x)
    atoms, batch = size(value)
    advantage = reshape(model.advantage(x), atoms, :, batch)
    # Center over actions independently for each atom and each state.
    return reshape(value, atoms, 1, batch) .+ (advantage .- mean(advantage; dims=2))
end

function reset_noise!(model::RainbowNetwork; rng::AbstractRNG=Random.default_rng())
    reset_noise!(model.value; rng)
    reset_noise!(model.advantage; rng)
    return model
end

function enable_noise!(model::RainbowNetwork, enabled::Bool)
    enable_noise!(model.value, enabled)
    enable_noise!(model.advantage, enabled)
    return model
end
