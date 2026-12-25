# Julia port of web_demo/src/sim.js and scripts/sim2sim.py (Apache-2.0).
# The MJB has 16 resizable mocap boxes. Updating their contact geometry,
# including BVH bounds, requires fields outside mj_getState/mj_setState.
# offsetof(mjModel, field) and offsetof(mjData, field) from the *pinned*
# 3.16.0 Linux x86-64 headers. Refuse any other ABI before accessing them.
const _MODEL = (nq=0, nv=8, nu=16, nbody=48, nbvh=56, ngeom=136, nmocap=568,
                body_bvhadr=2024, bvh_aabb=2064, geom_size=2528, geom_aabb=2536,
                geom_rbound=2544)
const _DATA = (qpos=160688, qvel=160696, ctrl=160736, mocap_pos=160768,
               mocap_quat=160776, sensordata=160808, xpos=160840, xmat=160856)
const _LIB = "libmujoco.so.3.16.0"
const _Ptr = Ptr{Cvoid}

asset_root() = get(ENV, "SVM_ROOT", joinpath(@__DIR__, "..", "assets"))
function _checked(path, sha)
    isfile(path) || throw(ArgumentError("missing $path — run scripts/download.jl"))
    open(bytes2hex ∘ SHA.sha256, path) == sha || throw(ArgumentError("unexpected SHA-256 for $path"))
    path
end

function _metadata(root)
    path = _checked(joinpath(root, "meta.json"),
        "b9cf9b0ba77c8257fca1ad96237635a37e997bb0e3634ad5337f69cdea34dd9e")
    JSON3.read(read(path))
end

mutable struct Simulator
    lib::_Ptr
    model::_Ptr
    data::_Ptr
    const meta::JSON3.Object
    boxes::Vector{Vector{Float64}}
    const last_action::Vector{Float64}
end

function _checkopen(s)
    isopen(s) || throw(ArgumentError("closed simulator"))
end
Base.isopen(s::Simulator) = s.lib != C_NULL
function _mj(s, name)
    _checkopen(s)
    Libdl.dlsym(s.lib, name)
end
function Base.close(s::Simulator)
    isopen(s) || return
    s.data == C_NULL || ccall(_mj(s,:mj_deleteData), Cvoid, (_Ptr,), s.data)
    s.model == C_NULL || ccall(_mj(s,:mj_deleteModel), Cvoid, (_Ptr,), s.model)
    Libdl.dlclose(s.lib)
    s.lib = s.data = s.model = C_NULL
    nothing
end

# Borrowed buffers are private, with the owner kept alive at all call sites.
_size(s, offset) = unsafe_load(Ptr{Int}(s.model + offset))
function _buffer(ptr, offset, dims, T=Float64)
    a = unsafe_load(Ptr{Ptr{T}}(ptr + offset))
    a == C_NULL && error("missing MuJoCo array")
    unsafe_wrap(Array, a, dims; own=false)
end

"""Open the public G1 demo model. Use one simulator per rollout worker and close it afterwards."""
function Simulator(root::AbstractString=asset_root(); library=joinpath(root, "mujoco", _LIB))
    Sys.islinux() && Sys.ARCH == :x86_64 || throw(ArgumentError("expected Linux x86-64"))
    meta = _metadata(root)
    path = _checked(joinpath(root, "model.mjb"),
        "c13f439dcc28fd410bb8b190b35bb1140dae92090480fd1324286629b3b94eed")
    _checked(library, "d89b5532a1ec9c4ca8744449d648233a2f7ae5d9e7b2ccddd692e11955f6cb04")
    flags = Libdl.RTLD_LAZY | Libdl.RTLD_DEEPBIND | Libdl.RTLD_NODELETE
    s = Simulator(Libdl.dlopen(library,flags), C_NULL, C_NULL, meta, Vector{Float64}[], zeros(29))
    try
        ccall(_mj(s,:mj_version), Cint, ()) == 3016000 || error("expected MuJoCo 3.16.0")
        s.model = ccall(_mj(s,:mj_loadModel), _Ptr, (Cstring,_Ptr), path,C_NULL)
        s.model == C_NULL && error("cannot load G1 model")
        m = _MODEL
        map(o -> _size(s,o),(m.nq,m.nv,m.nu,m.nbody,m.ngeom,m.nmocap)) ==
            (36,35,29,48,50,16) || error("unexpected G1 model layout")
        s.data = ccall(_mj(s,:mj_makeData), _Ptr, (_Ptr,), s.model)
        s.data == C_NULL && error("cannot allocate MuJoCo data")
        finalizer(close, s)
        return s
    catch
        close(s)
        rethrow()
    end
end

function _checked_vector(x, n)
    length(x) == n || throw(DimensionMismatch("expected $n elements"))
    a = Vector{Float64}(x)
    all(isfinite, a) || throw(ArgumentError("nonfinite input"))
    a
end

function _boxes(boxes)
    length(boxes) <= 16 || throw(ArgumentError("the model supports at most 16 boxes"))
    result = Vector{Float64}[]
    for box in boxes
        b = _checked_vector(box, 10)
        all(>(0), b[8:10]) && abs(norm(b[4:7]) - 1) < 1e-4 ||
            throw(ArgumentError("invalid box size or quaternion"))
        push!(result, b)
    end
    result
end

function _place!(s)
    m, d, slots = _MODEL, _DATA, s.meta.boxes
    sizes = _buffer(s.model, m.geom_size, (3,50))
    aabb = _buffer(s.model, m.geom_aabb, (6,50))
    rbound = _buffer(s.model, m.geom_rbound, 50)
    adr = _buffer(s.model, m.body_bvhadr, 48, Cint)
    bvh = _buffer(s.model, m.bvh_aabb, (6,_size(s,m.nbvh)))
    pos = _buffer(s.data, d.mocap_pos, (3,16))
    quat = _buffer(s.data, d.mocap_quat, (4,16))
    for i in eachindex(slots.mocap)
        box = i <= length(s.boxes) ? s.boxes[i] : slots.parked
        g, k = slots.geoms[i]+1, slots.mocap[i]+1
        pos[:,k] .= box[1:3]
        quat[:,k] .= box[4:7]
        sizes[:,g] .= 0.5 .* box[8:10]
        rbound[g] = norm(view(sizes,:,g))
        aabb[1:3,g] .= 0
        aabb[4:6,g] .= sizes[:,g]
        node = adr[slots.bodies[i]+1]
        node >= 0 && (bvh[:,node+1] .= aabb[:,g])
    end
end

"""Reset solver state and place the robot and obstacles. Quaternions are wxyz."""
function reset!(s::Simulator, qpos, qvel, boxes=())
    _checkopen(s)
    q, v, bs = _checked_vector(qpos,36), _checked_vector(qvel,35), _boxes(boxes)
    abs(norm(q[4:7])-1) < 1e-4 || throw(ArgumentError("invalid root quaternion"))
    GC.@preserve s begin
        ccall(_mj(s,:mj_resetData),Cvoid,(_Ptr,_Ptr),s.model,s.data)
        s.boxes = bs
        _place!(s)
        copyto!(_buffer(s.data,_DATA.qpos,36),q)
        copyto!(_buffer(s.data,_DATA.qvel,35),v)
        ccall(_mj(s,:mj_forward),Cvoid,(_Ptr,_Ptr),s.model,s.data)
    end
    fill!(s.last_action,0)
    s
end

function sim_state(s::Simulator)
    _checkopen(s)
    GC.@preserve s begin
        qpos = copy(_buffer(s.data,_DATA.qpos,36))
        qvel = copy(_buffer(s.data,_DATA.qvel,35))
    end
    all(isfinite,qpos) && all(isfinite,qvel) || error("nonfinite simulator state")
    (; qpos, qvel)
end

"""Projected gravity, gyro, joint offsets, velocities and previous raw action."""
function proprioception(s::Simulator)
    q, v = sim_state(s)
    meta = s.meta
    w,x,y,z = q[4:7]
    gravity = [-2*(x*z-w*y), -2*(y*z+w*x), 2*(x*x+y*y)-1]
    gyro = GC.@preserve s copy(_buffer(s.data,_DATA.sensordata,3)) # gyro_adr = 0
    vcat(gravity, gyro, q[meta.joint_qpos_adr .+ 1] .- meta.default_joint_pos,
         v[meta.joint_dof_adr .+ 1], s.last_action)
end

function depth(s::Simulator, camera; robot=true)
    _checkopen(s)
    GC.@preserve s render_depth(camera, _buffer(s.data,_DATA.xpos,(3,48)),
        _buffer(s.data,_DATA.xmat,(9,48)), s.boxes; robot)
end

"""Apply position targets in actuator order and refresh sensors after four physics steps."""
function apply!(s::Simulator, action)
    _checkopen(s)
    a = _checked_vector(action,29)
    m = s.meta
    _apply_targets!(s,a,m.default_joint_pos .+ m.action_scale .* a)
end

# The gait optimizer works directly in radians. Both paths use identical
# actuator indices, MuJoCo integration, sensor refresh and action history.
function _apply_targets!(s,a,targets)
    m = s.meta
    GC.@preserve s begin
        ctrl = _buffer(s.data,_DATA.ctrl,29)
        ctrl[m.joint_actuator .+ 1] .= targets
        for _ in 1:m.decimation
            ccall(_mj(s,:mj_step),Cvoid,(_Ptr,_Ptr),s.model,s.data)
        end
        ccall(_mj(s,:mj_forward),Cvoid,(_Ptr,_Ptr),s.model,s.data)
    end
    copyto!(s.last_action,a)
    s
end
