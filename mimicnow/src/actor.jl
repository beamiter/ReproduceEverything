# Julia port of the released MimicNow actor, robot drives and feature maps
# (wangyenjen/MimicNow, commit 5b88138, Apache-2.0).
export G1_JOINT_NAMES, DEFAULT_Q, ACTION_SCALE, ARMATURE, EFFORT_LIMIT, VELOCITY_LIMIT, KP, KD
export MimicActor, ActorHistory, load_actor, actor_observation, actor_goal, actor_action,
       action_target, mirror_action, mirror_observation, mirror_goal, ACTOR_SHA256

# Unitree SDK order throughout. In particular, all 6 joints of one leg are
# consecutive, not interleaved by depth in the kinematic tree.
const G1_JOINT_NAMES = let
    sides(parts) = [string(s, "_", p, "_joint") for s in ("left", "right") for p in parts]
    vcat(sides(("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")),
         ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
         sides(("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                "wrist_roll", "wrist_pitch", "wrist_yaw")))
end
const DEFAULT_Q = Float32[
    -0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
    0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0,
]
const _ACTOR_MOTORS = let
    a = (88., 32., 0.010177520)
    b = (139., 20., 0.025101925)
    c = (25., 37., 0.003609725)
    d = (50., 37., 2 * 0.003609725)
    e = (5., 22., 0.00425)
    leg = [a, b, a, b, d, d]
    arm = [c, c, c, c, c, e, e]
    [leg; leg; [a, d, d]; arm; arm]
end
const EFFORT_LIMIT = first.(_ACTOR_MOTORS)
const VELOCITY_LIMIT = getindex.(_ACTOR_MOTORS, 2)
const ARMATURE = last.(_ACTOR_MOTORS)
const _ACTOR_FREQ = 20 * 3.1415926535
const KP = ARMATURE .* _ACTOR_FREQ^2
const KD = 4 .* ARMATURE .* _ACTOR_FREQ
const ACTION_SCALE = Float32.(0.25 .* EFFORT_LIMIT ./ KP)
const _ACTOR_KD_OVER_KP = Float32.(KD ./ KP)

function _actor_vector(x, n)
    size(x) == (n,) || throw(DimensionMismatch("expected a vector with $n entries"))
    all(isfinite, x) || throw(ArgumentError("nonfinite actor input"))
    x
end

"""Map a total action to the 29 PD position setpoints (radians)."""
function action_target(a; offset=nothing)
    q0 = isnothing(offset) ? DEFAULT_Q : DEFAULT_Q .+ _actor_vector(offset, 29)
    q0 .+ ACTION_SCALE .* _actor_vector(a, 29)
end

# First two columns, in row-major order as in rotations.mat_to_6d.
_actor_rot6(R) = (R[1,1], R[1,2], R[2,1], R[2,2], R[3,1], R[3,2])

"""Noise-free observation. R maps pelvis to world, w is a world angular velocity."""
function actor_observation(state, a_prev, ref_R; offset=nothing)
    (; R, w, q, qd) = state
    size(R) == size(ref_R) == (3, 3) || throw(DimensionMismatch("pelvis rotation"))
    o = Vector{Float32}(undef, 99)
    o[1:29] .= _actor_vector(q, 29) .- DEFAULT_Q
    isnothing(offset) || (o[1:29] .-= _actor_vector(offset, 29))
    o[30:58] .= _actor_vector(qd, 29)
    o[59:61] .= R' * _actor_vector(w, 3)
    o[62:64] .= .-R[3, :]
    o[65:93] .= _actor_vector(a_prev, 29)
    o[94:99] .= _actor_rot6(R' * ref_R)
    _actor_vector(o, 99)
end

"""
    actor_goal(frames, f; K=10)

Build the goal from one reference clip (1-based). Use the current heading for
displacements and rotations, each future pelvis frame for velocities. Repeat
the last valid reference at the right edge.
"""
function actor_goal(frames, f::Integer; K::Integer=10)
    K > 0 || throw(ArgumentError("expected a positive lookahead"))
    origin = frames[f]
    fx, fy = origin.R[1,1], origin.R[2,1]
    n = sqrt(fx^2 + fy^2 + 1f-9)
    c, s = fx/n, fy/n
    Ht = [c s 0; -s c 0; 0 0 1]
    g = Matrix{Float32}(undef, 73, K)
    for k in 1:K
        (; p, R, v, w, q, qd) = frames[min(f + k, lastindex(frames))]
        g[1:3,k] .= Ht * (p - origin.p)
        g[4:9,k] .= _actor_rot6(Ht * R)
        g[10:12,k] .= R' * v
        g[13:15,k] .= R' * w
        g[16:44,k] .= _actor_vector(q, 29)
        g[45:73,k] .= 0.1f0 .* _actor_vector(qd, 29)
    end
    _actor_vector(vec(g), 73K)
end

const _ACTOR_J = [7:12; 1:6; 13:15; 23:29; 16:22]
const _ACTOR_JS = Float32[occursin(r"_(yaw|roll)_", n) ? -1 : 1 for n in G1_JOINT_NAMES]
const _ACTOR_POLAR = Float32[1, -1, 1]
const _ACTOR_ROT6 = Float32[1, -1, -1, 1, 1, -1]
const _ACTOR_OP = [_ACTOR_J; _ACTOR_J .+ 29; 59:64; _ACTOR_J .+ 64; 94:99]
const _ACTOR_OS = [_ACTOR_JS; _ACTOR_JS; -_ACTOR_POLAR; _ACTOR_POLAR; _ACTOR_JS; _ACTOR_ROT6]
const _ACTOR_GP = [1:15; _ACTOR_J .+ 15; _ACTOR_J .+ 44]
const _ACTOR_GS = [_ACTOR_POLAR; _ACTOR_ROT6; _ACTOR_POLAR; -_ACTOR_POLAR; _ACTOR_JS; _ACTOR_JS]

mirror_action(a::AbstractVector) = _actor_vector(a, 29)[_ACTOR_J] .* _ACTOR_JS
mirror_observation(o::AbstractVector) = _actor_vector(o, 99)[_ACTOR_OP] .* _ACTOR_OS
function mirror_observation(h::AbstractMatrix)
    size(h, 1) == 99 || throw(DimensionMismatch("expected 99 rows in observation history"))
    h[_ACTOR_OP, :] .* _ACTOR_OS
end
function mirror_goal(g::AbstractVector)
    !isempty(g) && length(g) % 73 == 0 || throw(DimensionMismatch("expected 73 entries per goal frame"))
    vec(reshape(g, 73, :)[_ACTOR_GP, :] .* _ACTOR_GS)
end

struct _ActorLayer
    weight::Matrix{Float32}
    bias::Vector{Float32}
end

"""The released 10-frame, 32-latent, reflection-equivariant controller."""
struct MimicActor
    seed::Int
    enc::NTuple{5,_ActorLayer}
    dec::NTuple{5,_ActorLayer}
    obs_mean::Vector{Float32}
    obs_std::Vector{Float32}
    goal_mean::Vector{Float32}
    goal_std::Vector{Float32}
end

"""Columns are observations ordered from oldest to newest. Call empty! at a new clip."""
mutable struct ActorHistory
    data::Matrix{Float32}
    initialized::Bool
end
ActorHistory() = ActorHistory(zeros(Float32, 99, 10), false)
ActorHistory(::MimicActor) = ActorHistory()
function Base.push!(h::ActorHistory, obs::AbstractVector)
    _actor_vector(obs, 99)
    if h.initialized
        copyto!(h.data, 1, h.data, 100, 99 * 9)
        h.data[:, end] .= obs
    else
        h.data .= obs
        h.initialized = true
    end
    h
end
function Base.empty!(h::ActorHistory)
    h.initialized = false
    fill!(h.data, 0)
    h
end

function _actor_mlp(layers, x)
    for (i, layer) in enumerate(layers)
        x = layer.weight * x .+ layer.bias
        if i < length(layers)
            @inbounds for j in eachindex(x)
                x[j] < 0 && (x[j] = expm1(x[j]))
            end
        end
    end
    x
end

"""Run both reflected views in one Float32 batch, including the reference PD prior."""
function actor_action(pi::MimicActor, hist::AbstractMatrix, goal::AbstractVector)
    size(hist) == (99, 10) || throw(DimensionMismatch("expected a 99 × 10 observation history"))
    all(isfinite, hist) || throw(ArgumentError("nonfinite history"))
    g = Float32.(_actor_vector(goal, 730))
    goals = hcat(g, mirror_goal(g))
    z = tanh.(_actor_mlp(pi.enc, (goals .- pi.goal_mean) ./ pi.goal_std))
    observations = Float32.(hist)
    h = hcat(observations, mirror_observation(observations))
    obs = reshape((h .- pi.obs_mean) ./ pi.obs_std, 990, 2)
    actions = _actor_mlp(pi.dec, vcat(z, obs))
    # The first future frame alone supplies the action prior, before averaging.
    @views actions .+= (goals[16:44, :] .- DEFAULT_Q .+
        0.25f0 .* _ACTOR_KD_OVER_KP .* (goals[45:73, :] .* 10f0)) ./ ACTION_SCALE
    a = 0.5f0 .* (actions[:, 1] .+ mirror_action(actions[:, 2]))
    _actor_vector(a, 29)
end
function actor_action(pi::MimicActor, hist::ActorHistory, goal::AbstractVector)
    hist.initialized || throw(ArgumentError("push an observation before computing an action"))
    actor_action(pi, hist.data, goal)
end

# SHA-256 pins the tensor storage order as well as the policy architecture.
# Read the raw little-endian storages directly, never the serialized pickle.
const ACTOR_SHA256 = [
    "1afd6a425b64dde70aefd10e97fbd6a4d56d82ae0b8a2361b70eb964608b4069",
    "38cb473bc88e837c025bdd5f100394b396bee2cde38cb950e8d34132a8b7a514",
    "15f6536757c456fde01ac9a29f0b04b94cb42bffd209a19ec6c137c7da1aa36b",
    "af3ae34dd56b94a3c1a438db3b0aee37092b70bb41b1edf69e945914cfda5255",
    "2c9ba929f216923411beb8e9d8f65a6a5f470cddb2f402bdcb0ebecaecebb018",
    "807396c36539e873a64b76720ed01d0fb116faf91aef4157ce96fda9f0688174",
    "79d3bd54a90ac2fea0ac67ce6356c3c879ec0d1a35ab37efad10bb99f4ebcc7e",
    "c703d85db402fafe1d35ff542bc9c57bfe1d118ea6f9f640e1eece2745cbb24d",
    "abc7e994a96a0315557677a31d349ef0552ae03507d7874899382fa6f486053b",
    "99e76fcc240d4c1a3cce3cb1018794357f603ca6676859ee395c81dddbb4b92d",
]
const _ACTOR_ENC = (730, 2048, 1024, 512, 256, 32)
const _ACTOR_DEC = (1022, 2048, 1024, 512, 256, 29)

function _pt_storages(path, hashes::AbstractVector)
    bytes = read(path)
    hash = bytes2hex(sha256(bytes))
    id = findfirst(==(hash), hashes)
    isnothing(id) && throw(ArgumentError("unrecognized MimicNow .pt SHA-256: $hash"))
    Base.ENDIAN_BOM == 0x04030201 || error("little-endian host required for .pt")
    zip = ZipFile.Reader(IOBuffer(bytes))
    try
        tensors = filter(f -> occursin(r"/data/[0-9]+$", f.name), zip.files)
        sort!(tensors; by=f -> parse(Int, basename(f.name)))
        id, [collect(reinterpret(Float32, read(t))) for t in tensors]
    finally
        close(zip)
    end
end

function _actor_pt(path)
    id, storages = _pt_storages(path, ACTOR_SHA256)
    readtensor(i) = storages[i+1]
    params = Dict{String,Any}("seed" => [id-1])
    for (network, dims, base) in (("enc", _ACTOR_ENC, 0), ("dec", _ACTOR_DEC, 10))
        for i in 0:2:8
            ni, no = dims[1+i÷2], dims[2+i÷2]
            params["$network.$i.weight"] = permutedims(reshape(readtensor(base+i), ni, no))
            params["$network.$i.bias"] = readtensor(base+i+1)
        end
    end
    for (i, name) in enumerate(("obs_norm.mean", "obs_norm.var", "obs_norm.count",
                               "goal_norm.mean", "goal_norm.var", "goal_norm.count",
                               "prior.default_q", "prior.alpha", "prior.kd_over_kp", "symmetric_policy"))
        params[name] = readtensor(19+i)
    end
    params
end

"""Load a SHA-256 pinned seed 0–9 .pt or a compatible convert_actor.py .npz."""
function load_actor(path::AbstractString)
    params = endswith(path, ".npz") ? NPZ.npzread(path) : _actor_pt(path)
    function param(name, dims)
        x = params[name]
        eltype(x) == Float32 && size(x) == dims && all(isfinite, x) ||
            throw(ArgumentError("invalid MimicNow tensor $name"))
        x
    end
    function network(name, dims)
        ntuple(5) do i
            key = "$name.$(2i-2)"
            _ActorLayer(param("$key.weight", (dims[i+1], dims[i])), param("$key.bias", (dims[i+1],)))
        end
    end
    function normalizer(name, width)
        μ = param("$(name)_norm.mean", (width,))
        v = param("$(name)_norm.var", (width,))
        all(>=(0), v) || throw(ArgumentError("negative $name variance"))
        μ, sqrt.(v .+ 1f-4)
    end
    only(params["symmetric_policy"]) == 1 || throw(ArgumentError("expected a symmetric policy"))
    for (name, value) in (("default_q", DEFAULT_Q), ("alpha", ACTION_SCALE), ("kd_over_kp", _ACTOR_KD_OVER_KP))
        param("prior.$name", (29,)) == value || throw(ArgumentError("unexpected action prior $name"))
    end
    MimicActor(only(params["seed"]), network("enc", _ACTOR_ENC), network("dec", _ACTOR_DEC),
               normalizer("obs", 99)..., normalizer("goal", 730)...)
end
