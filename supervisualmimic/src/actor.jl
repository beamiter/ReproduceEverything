# Match torch.nn.Linear / Conv2d defaults, with independent uniform biases.
function _actor_affine(rng, shape...)
    fan_in = prod(shape[1:end-1])
    bound = inv(sqrt(Float32(fan_in)))
    uniform(dims...) = (2f0 .* rand(rng, Float32, dims...) .- 1f0) .* bound
    # Convolution weights use WHIO, dense matrices use output × input.
    w = length(shape) == 2 ? uniform(shape[2], shape[1]) : uniform(shape...)
    return (; w, b=uniform(last(shape)))
end

function _actor_mlp(rng, n, hidden, m)
    widths = (n, hidden...)
    layers = ntuple(length(hidden)) do i
        affine = _actor_affine(rng, widths[i], widths[i+1])
        norm = (w=ones(Float32, widths[i+1]), b=zeros(Float32, widths[i+1]))
        (; affine, norm)
    end
    return (hidden=layers, output=_actor_affine(rng, last(widths), m))
end

"""
    init_actor(rng, goal_dim; hidden=(64,64,64,64), feature_dim=32, latent_dim=32)

Initialize the motion and vision encoders and shared decoder. The defaults
are compact for CPU training. Set `hidden=(2048,1024,512,256), feature_dim=128`
for the released vision network's widths. The depth CNN is the same in both.
"""
function init_actor(rng, goal_dim::Integer; hidden=(64,64,64,64),
                    feature_dim::Integer=32, latent_dim::Integer=32)
    !isempty(hidden) && all(d -> d isa Integer && d > 0, (goal_dim, hidden..., feature_dim, latent_dim)) ||
        throw(ArgumentError("actor dimensions must be positive integers"))
    motion = _actor_mlp(rng, goal_dim, hidden, latent_dim)
    cnn = (_actor_affine(rng, 5, 5, 1, 16), _actor_affine(rng, 3, 3, 16, 32),
           _actor_affine(rng, 3, 3, 32, 64))
    project = _actor_affine(rng, 5632, feature_dim)
    encoder = _actor_mlp(rng, feature_dim + 15 + 930, hidden, latent_dim)
    decoder = _actor_mlp(rng, latent_dim + 930, hidden, 29)
    return (; motion, cnn, project, encoder, decoder)
end

"""
    mixed_action(p, state, depth, direction, goal; tracker_count=size(state, 2)÷2)

Route the first `tracker_count` columns through the motion tracker and the
rest through the depth encoder. State and motion goal are already normalized.
Inputs have 930, 5046, 15 and `goal_dim` rows, respectively. Depth pixels and
direction commands are external observations, independent of the rollout.

Returns 29 × B actions and an unweighted 1 × B auxiliary latent imitation
loss. Only vision slots with an active tracker contribute to this loss.
"""
function mixed_action(p, state::AbstractMatrix, depth::AbstractMatrix,
                      direction::AbstractMatrix, goal::AbstractMatrix;
                      tracker_count::Integer=size(state, 2)÷2)
    n = size(state, 2)
    n > 0 && 0 <= tracker_count <= n || throw(ArgumentError("invalid tracker count or empty batch"))
    size(state, 1) == 930 || throw(DimensionMismatch("expected 930 state rows"))
    size(depth) == (5046, n) || throw(DimensionMismatch("expected 5046 × $n depth"))
    size(direction) == (15, n) || throw(DimensionMismatch("expected 15 × $n commands"))
    goal_dim = size(first(p.motion.hidden).affine.w, 2)
    size(goal) == (goal_dim, n) || throw(DimensionMismatch("expected $goal_dim × $n motion goals"))

    if tracker_count == n
        z = tanh.(_policy_mlp(p.motion, goal))
        return (action=_policy_decode(p, state, z), aux=zeros(Float32, 1, n))
    end

    slots = (tracker_count+1):n
    history = state[:, slots]
    pixels = ignore_derivatives(depth[:, slots])
    commands = ignore_derivatives(direction[:, slots])
    vision = _policy_encode(p, history, pixels, commands)
    if tracker_count == 0
        return (action=_policy_decode(p, state, vision.latent), aux=zeros(Float32, 1, n))
    end

    tracker = tanh.(_policy_mlp(p.motion, goal[:, 1:tracker_count]))
    action = _policy_decode(p, state, hcat(tracker, vision.latent))

    # The teacher is queried at each *vision* robot's own goal. Reuse its
    # image embedding, but cut off gradients through the history for BC only.
    target = ignore_derivatives() do
        tanh.(_policy_mlp(p.motion, goal[:, slots]))
    end
    student = _vision_latent(p, ignore_derivatives(history), vision.vision, commands)
    aux = hcat(zeros(Float32, 1, tracker_count), mean(abs2, student .- target; dims=1))
    return (; action, aux)
end
