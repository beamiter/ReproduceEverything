"""The frozen history normalizer and trainable vision policy from the G1 export."""
struct VisionPolicy{P}
    mean::Vector{Float32}
    scale::Vector{Float32}
    params::P
end

# This reader is private to a single, digest-checked ONNX graph. At the three
# protobuf levels we visit all fields are varints or length-delimited.
const _POLICY_DIGEST = "e2c855c0416d7a5daa82840789cee4f6216c9dd6bd1a5e42e01081bb34bf7985"

function _onnx_varint(io)
    value = 0
    for shift in 0:7:63
        b = read(io, UInt8)
        value |= Int(b & 0x7f) << shift
        b < 128 && return value
    end
    throw(ArgumentError("invalid ONNX integer"))
end

function _onnx_fields(bytes, field)
    io = IOBuffer(bytes)
    messages = Vector{UInt8}[]
    while !eof(io)
        tag = _onnx_varint(io)
        wire = tag & 7
        if wire == 0
            _onnx_varint(io)
        elseif wire == 2
            n = _onnx_varint(io)
            tag >> 3 == field ? push!(messages, read(io, n)) : skip(io, n)
        else
            throw(ArgumentError("unexpected wire type $wire in ONNX export"))
        end
    end
    return messages
end

"""
    load_policy(path)

Read the official uncompressed `policy.f32.onnx` in Julia. The SHA-256 binds
the initializer names, shapes and operations below to the verified export.
"""
function load_policy(path::AbstractString)
    bytes = read(path)
    digest = bytes2hex(SHA.sha256(bytes))
    digest == _POLICY_DIGEST || throw(ArgumentError("unsupported vision policy SHA-256 $digest"))
    graph = only(_onnx_fields(bytes, 7)) # ModelProto.graph
    tensors = Dict{String,Vector{Float32}}()
    for t in _onnx_fields(graph, 5)      # GraphProto.initializer
        name = String(only(_onnx_fields(t, 8)))
        raw = only(_onnx_fields(t, 9))   # TensorProto.raw_data
        tensors[name] = reinterpret.(Float32, ltoh.(reinterpret(UInt32, raw)))
    end
    take(name) = pop!(tensors, name)
    function dense(name, n, m)
        # Output-major ONNX Gemm weights become column-major m × n.
        w = permutedims(reshape(take(name * ".weight"), n, m))
        return (; w, b=take(name * ".bias"))
    end
    function mlp(name, n, m)
        widths = (n, 2048, 1024, 512, 256, m)
        hidden = ntuple(4) do i
            j = 3 * (i - 1)
            affine = dense("$name.$j", widths[i], widths[i+1])
            norm = (w=take("$name.$(j+1).weight"), b=take("$name.$(j+1).bias"))
            (; affine, norm)
        end
        return (; hidden, output=dense("$name.12", widths[5], m))
    end
    channels = (1, 16, 32, 64)
    cnn = ntuple(3) do i
        k = i == 1 ? 5 : 3
        name = "encoder.cnn.$(2i-2)"
        w = reshape(take(name * ".weight"), k, k, channels[i], channels[i+1])
        (; w, b=take(name * ".bias"))
    end
    params = (; cnn, project=dense("encoder.project", 5632, 128),
              encoder=mlp("encoder.mlp", 1073, 32), decoder=mlp("decoder", 962, 29))
    policy = VisionPolicy(take("obs_normalizer._mean"), take("onnx::Div_175"), params)
    isempty(tensors) || error("unconsumed ONNX parameters")
    return policy
end

_policy_dense(p, x) = p.w * x .+ p.b

# Columns are independent samples. Keep the batch computations differentiable
# so the encoder and decoder can also be used separately during learning.
function _policy_mlp(p, x)
    for layer in p.hidden
        y = _policy_dense(layer.affine, x)
        centered = y .- mean(y; dims=1)
        scale = sqrt.(mean(abs2, centered; dims=1) .+ 1f-5)
        x = NNlib.gelu_erf.(layer.norm.w .* (centered ./ scale) .+ layer.norm.b)
    end
    return _policy_dense(p.output, x)
end

function _policy_vision(p, depth)
    # ONNX stores width last, Julia stores width first. flipped=true gives
    # PyTorch cross-correlation, with the complete 11 × 8 × 64 feature map.
    x = reshape(depth, 87, 58, 1, :)
    for layer in p.cnn
        y = NNlib.conv(x, layer.w; stride=2, pad=size(layer.w, 1) ÷ 2, flipped=true)
        x = NNlib.elu.(y .+ reshape(layer.b, 1, 1, :, 1))
    end
    return NNlib.elu.(_policy_dense(p.project, reshape(x, :, size(x, 4))))
end

_vision_latent(p, state, vision, command) =
    tanh.(_policy_mlp(p.encoder, vcat(vision, command, state)))

function _policy_encode(p, state, depth, command)
    vision = _policy_vision(p, depth)
    latent = _vision_latent(p, state, vision, command)
    return (; vision, latent)
end

_policy_decode(p, state, latent) = _policy_mlp(p.decoder, vcat(latent, state))

"""Return the 930 normalized history, 128 visual and 32 bounded latent features."""
function policy_features(policy::VisionPolicy, history::AbstractMatrix, depth::AbstractVector,
                         command::Integer)
    size(history) == (93, 10) || throw(DimensionMismatch("expected 93 × 10 history"))
    length(depth) == 87 * 58 || throw(DimensionMismatch("expected 5046 depth pixels"))
    0 <= command < 15 || throw(ArgumentError("command must be in 0:14"))
    state = vec((Float32.(history) .- policy.mean) ./ policy.scale)
    image = depth isa Vector{Float32} ? depth : Vector{Float32}(depth)
    all(isfinite, state) && all(isfinite, image) || throw(ArgumentError("non-finite policy input"))
    onehot = Float32.((0:14) .== command)
    features = _policy_encode(policy.params, state, image, onehot)
    return (; state, vision=vec(features.vision), latent=vec(features.latent))
end

"""
    policy_action(policy, history, depth, command)

Compute 29 raw G1 actions. `history` is 93 × 10, oldest column first.
`depth` contains the delayed camera image (87 pixels per row, 58 rows).
The command index is zero-based, as in the exported controller.
"""
function policy_action(policy::VisionPolicy, history::AbstractMatrix, depth::AbstractVector,
                       command::Integer)
    f = policy_features(policy, history, depth, command)
    return _policy_decode(policy.params, f.state, f.latent)
end
