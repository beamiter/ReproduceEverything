# This is a reader for six immutable exports, not a general ONNX interpreter.
const POLICIES = (:g1_ppo, :g1_fastsac, :t1_ppo, :t1_fastsac, :dance_ppo, :dance_fastsac)
const RELEASES = (
    "c9d310f479c2da1e86f468de24f64e102a2a275c14eed0fa341473612d942294",
    "8346fd90778439395922a8c7256f24125ae84b8dea949128bac9e23c02bc7717",
    "072e6cd989db4c62f45947a0c3393842e2cebde803e6185ef169a5673dbbdd69",
    "577d5b6dac8cc9a198b9eb9114b319df3ed4f95b3e84908377ad7a39b10f9fe3",
    "50c0d577bd950e7a1df74be8fb5e2cef597f8090b1b219b300bbd2711eb23e5f",
    "514ea0661a2b92b1bfafb0b0f51b95940b88d6d6f7376f3d044af0c1f8c9f24b")
const MODEL_DIR = normpath(@__DIR__, "..", "models")

struct Dense
    w::Matrix{Float32}
    b::Vector{Float32}
end
(d::Dense)(x) = d.w*x .+ d.b

struct Policy
    name::Symbol
    robot::Symbol
    sac::Bool
    sha256::String
    names::Vector{String}
    kp::Vector{Float64}
    kd::Vector{Float64}
    center::Vector{Float32}
    divisor::Vector{Float32}
    layers::NTuple{4,Dense}
    norms::Vector{Tuple{Vector{Float32},Vector{Float32}}}
    scale::Vector{Float32}
    bias::Vector{Float32}
    clip::Matrix{Float32} # joint angles, velocities, torso xyz and quaternion xyzw
end
tracking(p::Policy) = size(p.clip,2) > 0

function _varint(io)
    n = 0
    for shift in 0:7:63
        b = read(io,UInt8)
        n |= Int(b & 0x7f) << shift
        b < 128 && return n
    end
    error("invalid protobuf varint")
end

function _ranges(data, id)
    io = IOBuffer(data)
    out = UnitRange{Int}[]
    while !eof(io)
        tag = _varint(io)
        wire = tag & 7
        if wire == 0
            _varint(io)
        elseif wire == 2
            n = _varint(io)
            tag >> 3 == id && push!(out,position(io)+1:position(io)+n)
            skip(io,n)
        elseif wire == 5 || wire == 1
            skip(io, wire == 5 ? 4 : 8)
        else
            error("invalid wire type")
        end
    end
    out
end
_fields(data,id) = [data[r] for r in _ranges(data,id)]
_field(data,id) = data[only(_ranges(data,id))]
_tensor(t) = copy(reinterpret(Float32, _field(t,9)))

function _motion(graph,frames)
    # The four large Constant tensors are gathered using min(time_step, last).
    table = Dict{String,Vector{Float32}}()
    for node in _fields(graph,1)
        String(_field(node,4)) == "Constant" || continue
        name = String(_field(node,2))
        occursin(r"^/Constant_[2-5]_output_0$",name) || continue
        table[name] = _tensor(_field(_field(node,5),5))
    end
    reduce(vcat, [reshape(table["/Constant_$(i+1)_output_0"],d,frames)
                  for (i,d) in enumerate((29,29,3,4))])
end

function _release(name,models)
    id = findfirst(==(name), POLICIES)
    isnothing(id) && throw(ArgumentError("unknown Holosoma release: $name"))
    robot = id in (3,4) ? :t1 : :g1
    sac, wbt = iseven(id), id >= 5
    algorithm = sac ? "fastsac" : "ppo"
    stem = "$(robot)_29dof"
    path = wbt ? "wbt/$(algorithm)_$(stem)_dancing.onnx" : "loco/$stem/$(algorithm)_$stem.onnx"
    bytes = read(joinpath(models,path))
    digest = bytes2hex(sha256(bytes))
    digest == RELEASES[id] || throw(ArgumentError("unexpected SHA-256 for $path"))
    Base.ENDIAN_BOM == 0x04030201 || error("little-endian host required")
    (;bytes,digest,robot,sac,wbt)
end

_actor_keys(sac) = sac ? ("net.0","net.3","net.6","fc_mu.0") : ntuple(i->"module.$(2i-2)",4)

"""Load a bundled PPO or FastSAC actor, validating the entire ONNX before decoding it."""
function load_policy(name::Symbol; models=MODEL_DIR, motion=nothing)
    (;bytes,digest,robot,sac,wbt) = _release(name,models)
    meta = Dict(String(_field(m,1))=>String(_field(m,2)) for m in _fields(bytes,14))
    graph = _field(bytes,7)
    params = Dict(String(_field(t,8))=>_tensor(t) for t in _fields(graph,5))
    take(s) = pop!(params,only(filter(k -> endswith(k,s),collect(keys(params)))))
    width = wbt ? 154 : 100
    center = sac || wbt ? take("normalizer._mean") : zeros(Float32,width)
    divisor = sac || wbt ? pop!(params,only(filter(k -> startswith(k,"onnx::Div_"),collect(keys(params))))) :
                           ones(Float32,width)
    layers = map(_actor_keys(sac)) do prefix
        b = take(prefix*".bias")
        Dense(permutedims(reshape(take(prefix*".weight"),:,length(b))), b)
    end
    norms = [(take("net.$i.weight"),take("net.$i.bias")) for i in (sac ? (1,4,7) : ())]
    scale = sac ? take("action_scale") : ones(Float32,29)
    bias = sac ? take("action_bias") : zeros(Float32,29)
    isempty(params) || error("unexpected tensors")
    joints = JSON3.read(meta["dof_names"],Vector{String})
    !isnothing(motion) && !wbt && throw(ArgumentError("custom references require a WBT actor"))
    clip = if !isnothing(motion)
        _read_motion(motion,joints)
    else
        wbt ? _motion(graph,sac ? 6774 : 6574) : zeros(Float32,65,0)
    end
    Policy(name,robot,sac,digest,joints,
           JSON3.read(meta["kp"],Vector{Float64}),JSON3.read(meta["kd"],Vector{Float64}),
           center,divisor,layers,norms,scale,bias,clip)
end

function _normalize(x)
    z = x .- mean(x;dims=1)
    z ./ sqrt.(mean(abs2,z;dims=1) .+ 1f-5)
end
_silu(x) = x/(1f0+exp(-x))
_elu(x) = x > 0 ? x : expm1(x)

"""Return 29 raw actor outputs per column of the 100- or 154-row observation."""
function predict(p::Policy,obs::AbstractVecOrMat{<:Real})
    size(obs,1) == length(p.center) || throw(DimensionMismatch("actor observation"))
    all(isfinite,obs) || throw(ArgumentError("nonfinite observation"))
    x = (Float32.(obs) .- p.center) ./ p.divisor
    for i in 1:3
        y = p.layers[i](x)
        if p.sac
            γ,β = p.norms[i]
            x = _silu.(_normalize(y) .* γ .+ β)
        else
            x = _elu.(y)
        end
    end
    a = p.layers[4](x)
    p.sac && (a = tanh.(a) .* p.scale .+ p.bias)
    all(isfinite,a) || error("nonfinite policy output")
    a
end

"""Read a zero-based reference frame. The last frame is held beyond the clip."""
function reference(p::Policy,t::Integer)
    tracking(p) && t >= 0 || throw(ArgumentError("expected a dance policy and a nonnegative time step"))
    k = 1 + min(t,size(p.clip,2)-1)
    (joint_pos=p.clip[1:29,k],joint_vel=p.clip[30:58,k],
     ref_pos_xyz=p.clip[59:61,k],ref_quat_xyzw=p.clip[62:65,k])
end

"""Write the actor and current motion into the release graph, preserving PD metadata."""
function export_onnx(p::Policy,path::AbstractString)
    ispath(path) && throw(ArgumentError("output already exists"))
    (;bytes,digest) = _release(p.name,MODEL_DIR)
    digest == p.sha256 || error("wrong release")
    # Patch fixed-size learned tensors before resizing the WBT constants.
    graph = only(_ranges(bytes,7))
    values = Dict{String,Vector{Float32}}()
    for (key,d) in zip(_actor_keys(p.sac),p.layers)
        values[key*".weight"] = vec(permutedims(d.w))
        values[key*".bias"] = d.b
    end
    for (i,(γ,β)) in enumerate(p.norms)
        values["net.$(3i-2).weight"] = γ
        values["net.$(3i-2).bias"] = β
    end
    if p.sac || tracking(p)
        values["normalizer._mean"] = p.center
        values["divisor"] = p.divisor
    end
    for span in _ranges(bytes[graph],5)
        tensor = graph[span]
        name = String(_field(bytes[tensor],8))
        startswith(name,"onnx::Div_") && (name="divisor")
        matches = filter(k->endswith(name,k),collect(keys(values)))
        isempty(matches) && continue
        v = pop!(values,only(matches))
        all(isfinite,v) || error("invalid actor parameters")
        target = tensor[only(_ranges(bytes[tensor],9))]
        length(target) == sizeof(v) || error("tensor shape mismatch")
        bytes[target] = reinterpret(UInt8,v)
    end
    isempty(values) || error("missing trainable tensors")
    tracking(p) && (bytes = _motion_graph(bytes,p.clip))
    write(path,bytes)
    bytes2hex(sha256(bytes))
end
