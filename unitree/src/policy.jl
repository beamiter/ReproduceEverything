const _WEIGHTS_SHA256 = (
    g1   = "cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d",
    h1   = "44a0fbceb81f3877833ae9a398d039bea1759cb0d3c8188181013885f70589eb",
    h1_2 = "ea3003268d5d2e4b5004eb26d0969fbfdedced265ceeec7bf0b335309259cc80")

"""SHA-256 digest of Unitree's published motion.pt for this robot."""
function weights_sha256(robot::Symbol)
    hasproperty(_WEIGHTS_SHA256,robot) || throw(ArgumentError("unknown Unitree robot $robot"))
    return getproperty(_WEIGHTS_SHA256,robot)
end

struct _Linear
    weight::Matrix{Float32}
    bias::Vector{Float32}
end

"""Recurrent locomotion policy. Each independent rollout uses its own `Memory`."""
struct Policy
    robot::Symbol
    input::_Linear
    recurrent::_Linear
    actor::_Linear
    output::_Linear
end

"""
    load_policy(path) -> Policy

Read an official Unitree G1, H1 or H1-2 TorchScript archive. Identify the
model by content before decoding the ZIP. No pickle or TorchScript is run.
"""
function load_policy(path::AbstractString)
    bytes = read(path)
    digest = bytes2hex(SHA.sha256(bytes))
    robot = findfirst(==(digest),_WEIGHTS_SHA256)
    isnothing(robot) && throw(ArgumentError("unsupported Unitree checkpoint SHA-256 $digest"))
    zip = ZipArchives.ZipReader(bytes)
    # These three exports store contiguous little-endian Float32 tensors.
    # The first two buffers are zero initial states, supplied by Memory.
    function tensor(index)
        raw = ZipArchives.zip_readentry(zip,"policy_lstm_1/data/$index")
        return copy(reinterpret(Float32,ltoh.(reinterpret(UInt32,raw))))
    end
    function linear(w,b)
        bias = tensor(b)
        # PyTorch lays out each output row contiguously.
        weight = permutedims(reshape(tensor(w),:,length(bias)))
        return _Linear(weight,bias)
    end
    return Policy(robot,linear(6,8),linear(7,9),linear(2,3),linear(4,5))
end

"""Single-stream LSTM state and reusable inference buffers for a `Policy`."""
struct Memory
    robot::Symbol
    hidden::Vector{Float32}
    cell::Vector{Float32}
    input::Vector{Float32}
    gates::Vector{Float32}
    recurrent::Vector{Float32}
    latent::Vector{Float32}
    action::Vector{Float32}
end

function Memory(p::Policy)
    return Memory(p.robot,zeros(Float32,64),zeros(Float32,64),
                  zeros(Float32,size(p.input.weight,2)),zeros(Float32,256),
                  zeros(Float32,256),zeros(Float32,32),zeros(Float32,length(p.output.bias)))
end

"""Restore the zero hidden and cell states of a fresh rollout."""
function reset!(m::Memory)
    fill!(m.hidden,0f0)
    fill!(m.cell,0f0)
    return m
end

@inline _sigmoid(x) = inv(1f0 + exp(-x))

"""
    act!(dest, memory, policy, obs)

Advance one policy frame and return `dest` containing the raw action. The
observation and destination must be vectors of length 47 and 12 for G1 and
H1-2, or 41 and 10 for H1. Computation and recurrent state use Float32.
"""
function act!(dest::AbstractVector{<:AbstractFloat},m::Memory,p::Policy,obs::AbstractVector{<:Real})
    m.robot === p.robot || throw(ArgumentError("memory for $(m.robot) cannot run $(p.robot)"))
    length(obs) == length(m.input) || throw(DimensionMismatch("expected $(length(m.input)) observations"))
    length(dest) == length(m.action) || throw(DimensionMismatch("expected $(length(m.action)) actions"))
    copyto!(m.input,obs)
    all(isfinite,m.input) || throw(ArgumentError("nonfinite observation"))

    g = m.gates
    mul!(g,p.input.weight,m.input)
    mul!(m.recurrent,p.recurrent.weight,m.hidden)
    @. g = (g + p.input.bias) + (m.recurrent + p.recurrent.bias)
    all(isfinite,g) || throw(ArgumentError("nonfinite LSTM gate"))
    # PyTorch packs input, forget, cell candidate and output in this order.
    for i in 1:64
        c = _sigmoid(g[i+64])*m.cell[i] + _sigmoid(g[i])*tanh(g[i+128])
        m.cell[i] = c
        m.hidden[i] = _sigmoid(g[i+192])*tanh(c)
    end

    mul!(m.latent,p.actor.weight,m.hidden)
    for i in eachindex(m.latent)
        x = m.latent[i] + p.actor.bias[i]
        m.latent[i] = x < 0f0 ? expm1(x) : x  # ELU, alpha = 1
    end
    mul!(m.action,p.output.weight,m.latent)
    m.action .+= p.output.bias
    return copyto!(dest,m.action)
end
