# Only the six digest-checked RSS 2025 exports are supported. Like the
# SuperVisualMimic reader, skip unrelated protobuf fields without decoding them.
function varint(io)
    n = 0
    for shift in 0:7:63
        b = read(io, UInt8)
        n |= Int(b & 0x7f) << shift
        b < 128 && return n
    end
    throw(ArgumentError("invalid protobuf integer"))
end

function fields(bytes, id)
    io = IOBuffer(bytes)
    values = Vector{UInt8}[]
    while !eof(io)
        tag = varint(io)
        if tag & 7 == 0
            varint(io)
        elseif tag & 7 == 2
            len = varint(io)
            tag >> 3 == id ? push!(values, read(io, len)) : skip(io, len)
        else
            throw(ArgumentError("unexpected protobuf wire type"))
        end
    end
    values
end

struct Dense
    weight::Matrix{Float32}
    bias::Vector{Float32}
end

struct Policy
    robot::Symbol
    mean::Vector{Float32}
    gain::Vector{Float32}
    layers::NTuple{4,Dense}
end

"""Load an original Playground ONNX export, checking its SHA before parsing."""
function load_policy(robot::Symbol; root=assets_root())
    robot in robots || throw(ArgumentError("unknown robot $robot"))
    path = "onnx/$(robot)_policy.onnx"
    bytes = read(joinpath(root, path))
    bytes2hex(SHA.sha256(bytes)) == HASHES[path] || throw(ArgumentError("unexpected SHA-256 for $path"))
    graph = only(fields(bytes, 7))
    tensors = Dict{String,Vector{Float32}}()
    for tensor in fields(graph, 5)
        name = String(only(fields(tensor, 8)))
        raw = only(fields(tensor, 9))
        tensors[name] = reinterpret.(Float32, ltoh.(reinterpret(UInt32, raw)))
    end
    n, m = DIMS[robot]
    widths = (n, 512, 256, 128, 2m)
    layers = ntuple(4) do i
        prefix = "mlp_1/MLP_0_1/hidden_$(i-1)_1/"
        # Each Gemm uses transB=0. The file is row-major [in, out].
        w = reshape(pop!(tensors, prefix * "Cast/ReadVariableOp:0"), widths[i+1], widths[i])
        b = pop!(tensors, prefix * "BiasAdd/ReadVariableOp:0")
        Dense(w, b)
    end
    mean = pop!(tensors, "mlp_1/sub/ReadVariableOp:0")
    gain = pop!(tensors, "ConstantFolding/mlp_1/truediv_recip:0")
    isempty(tensors) || error("unconsumed weights")
    Policy(robot, mean, gain, layers)
end

"""Compute deterministic actions for one observation or a matrix of columns."""
function predict(policy::Policy, obs::AbstractVecOrMat{<:Real})
    n, m = DIMS[policy.robot]
    size(obs, 1) == n || throw(DimensionMismatch("expected $n observations"))
    x = (Float32.(obs) .- policy.mean) .* policy.gain
    all(isfinite, x) || throw(ArgumentError("nonfinite input"))
    for i in 1:4
        layer = policy.layers[i]
        x = layer.weight * x .+ layer.bias
        i == 4 || (@. x = x / (1f0 + exp(-x)))
    end
    # Split the Gaussian head, discard the scale and squash the mean.
    tanh.(selectdim(x, 1, 1:m))
end
