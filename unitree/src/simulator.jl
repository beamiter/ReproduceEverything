# MuJoCo owns the models and data. Access the state through the public C API
# so the Julia controller never depends on the mjData or mjModel layout.
const _MJPtr = Ptr{Cvoid}
const _MJ_TIME = 1
const _MJ_QPOS = 2
const _MJ_QVEL = 4
const _MJ_CTRL = 32

"""One headless Unitree RL Gym scene. Call `close(sim)` after use."""
mutable struct Simulator
    const robot::Symbol
    const n::Int
    lib::_MJPtr
    model::_MJPtr
    data::_MJPtr
end

function _mj(s::Simulator,name)
    s.lib == C_NULL && throw(ArgumentError("simulator is closed"))
    return Libdl.dlsym(s.lib,name)
end

function Base.close(s::Simulator)
    s.lib == C_NULL && return
    s.data == C_NULL || ccall(_mj(s,:mj_deleteData),Cvoid,(_MJPtr,),s.data)
    s.model == C_NULL || ccall(_mj(s,:mj_deleteModel),Cvoid,(_MJPtr,),s.model)
    Libdl.dlclose(s.lib)
    s.lib = s.model = s.data = C_NULL
    return
end

mj_version(s::Simulator) = GC.@preserve s unsafe_string(ccall(_mj(s,:mj_versionString),Cstring,()))

function _compile_scene(s,path)
    # Keep the XML specification local to this load, including mesh paths
    # relative to the official scene and its included robot description.
    msg = zeros(UInt8,2048)
    spec = ccall(_mj(s,:mj_parseXML),_MJPtr,(Cstring,_MJPtr,Ptr{UInt8},Cint),
                 path,C_NULL,msg,length(msg))
    spec == C_NULL && error("MuJoCo XML: "*unsafe_string(pointer(msg)))
    try
        model = ccall(_mj(s,:mj_compile),_MJPtr,(_MJPtr,_MJPtr),spec,C_NULL)
        if model == C_NULL
            err = ccall(_mj(s,:mjs_getError),Cstring,(_MJPtr,),spec)
            error("MuJoCo model: "*(err == C_NULL ? "compile failed" : unsafe_string(err)))
        end
        return model
    finally
        ccall(_mj(s,:mj_deleteSpec),Cvoid,(_MJPtr,),spec)
    end
end

function _check_model(s,cfg)
    n = s.n
    count(sig) = ccall(_mj(s,:mj_stateSize),Cint,(_MJPtr,Cuint),s.model,sig)
    (count(_MJ_QPOS),count(_MJ_QVEL),count(_MJ_CTRL)) == (7+n,6+n,n) ||
        throw(ArgumentError("expected a floating base with $n motors for $(s.robot)"))
    # G1 and H1-2 have equal dimensions but different hip joint orders.
    id(kind,name) = ccall(_mj(s,:mj_name2id),Cint,(_MJPtr,Cint,Cstring),s.model,kind,name)
    for (k,name) in enumerate(cfg.joint_names)
        # mjOBJ_JOINT=3 starts with the free joint. mjOBJ_ACTUATOR=19
        # starts with the first motor and has no free-base entry.
        id(3,name) == k && id(19,name) == k-1 ||
            throw(ArgumentError("unexpected joint or actuator order at $name"))
    end
end

"""Load an unmodified upstream scene using a double-precision MuJoCo library."""
function Simulator(root,robot::Symbol;library=get(ENV,"MUJOCO_LIBRARY","libmujoco"))
    path = scene_path(root,robot)
    isfile(path) || throw(ArgumentError("missing Unitree scene $path"))
    # Keep the Linux mapping alive across rollouts to reuse MuJoCo's mesh cache.
    flags = Libdl.RTLD_LAZY | Libdl.RTLD_DEEPBIND
    Sys.islinux() && (flags |= Libdl.RTLD_NODELETE)
    cfg = config(robot)
    s = Simulator(robot,cfg.n,Libdl.dlopen(library,flags),C_NULL,C_NULL)
    try
        probe = fill(NaN,4)
        ccall(_mj(s,:mju_unit4),Cvoid,(Ptr{Cdouble},),probe)
        probe == [1.,0.,0.,0.] || throw(ArgumentError("expected double-precision MuJoCo"))
        s.model = _compile_scene(s,path)
        _check_model(s,cfg)
        s.data = ccall(_mj(s,:mj_makeData),_MJPtr,(_MJPtr,),s.model)
        s.data == C_NULL && error("failed to allocate MuJoCo state")
        # All three XMLs use the default timestep. Measure it once and
        # undo the probe before the first PD update.
        ccall(_mj(s,:mj_step),Cvoid,(_MJPtr,_MJPtr),s.model,s.data)
        dt = sim_time(s)
        dt == cfg.dt || throw(ArgumentError("expected a $(cfg.dt) s physics step, got $dt s"))
        reset!(s)
        finalizer(close,s)
        return s
    catch
        close(s)
        rethrow()
    end
end

"""Restore XML qpos, zero velocities, time, controls and solver history."""
function reset!(s::Simulator)
    ccall(_mj(s,:mj_resetData),Cvoid,(_MJPtr,_MJPtr),s.model,s.data)
    return s
end

function sim_time(s::Simulator)
    t = Ref{Cdouble}()
    GC.@preserve s ccall(_mj(s,:mj_getState),Cvoid,(_MJPtr,_MJPtr,Ref{Cdouble},Cuint),
                         s.model,s.data,t,_MJ_TIME)
    return t[]
end

"""Copy native qpos and qvel, preserving wxyz and body-frame angular velocity."""
function sim_state(s::Simulator)
    function read_state(sig,n)
        v = Vector{Float64}(undef,n)
        GC.@preserve s ccall(_mj(s,:mj_getState),Cvoid,(_MJPtr,_MJPtr,Ptr{Cdouble},Cuint),
                             s.model,s.data,v,sig)
        all(isfinite,v) || error("nonfinite MuJoCo state")
        return v
    end
    return (qpos=read_state(_MJ_QPOS,7+s.n),qvel=read_state(_MJ_QVEL,6+s.n))
end

"""Apply motor torques for one 2 ms step. MuJoCo enforces the XML force limits."""
function physics_step!(s::Simulator,tau)
    size(tau) == (s.n,) || throw(DimensionMismatch("expected $(s.n) torques"))
    ctrl = convert(Vector{Float64},tau)
    all(isfinite,ctrl) || throw(ArgumentError("nonfinite motor torques"))
    ccall(_mj(s,:mj_setState),Cvoid,(_MJPtr,_MJPtr,Ptr{Cdouble},Cuint),s.model,s.data,ctrl,_MJ_CTRL)
    ccall(_mj(s,:mj_step),Cvoid,(_MJPtr,_MJPtr),s.model,s.data)
    return s
end
