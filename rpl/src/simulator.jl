# The native library is optional. No simulator is loaded for checkpoint inference.
const _HANDLE = Ptr{Cvoid}
const _SIM_LIMITS = [repeat([88.,88,88,139,50,50],2);88;50;50;repeat([25.,25,25,25,25,5,5],2)]

"""Single-owner MuJoCo 3.x simulator. Call close when done."""
mutable struct Simulator
    lib::_HANDLE
    model::_HANDLE
    data::_HANDLE
    ids::NamedTuple
    original::Vector{Float64}
    forces::Matrix{Float64}
    controls::Vector{Float64}
    terrain::Union{Nothing,Terrain}
    ticks::Int
end

function Base.close(s::Simulator)
    s.lib == C_NULL && return
    s.data == C_NULL || ccall(Libdl.dlsym(s.lib,:mj_deleteData),Cvoid,(_HANDLE,),s.data)
    s.model == C_NULL || ccall(Libdl.dlsym(s.lib,:mj_deleteModel),Cvoid,(_HANDLE,),s.model)
    Libdl.dlclose(s.lib)
    s.lib = s.model = s.data = C_NULL
    return
end

function _mj(s,name)
    s.lib == C_NULL && throw(ArgumentError("simulator is closed"))
    return Libdl.dlsym(s.lib,name)
end
function _mj_id(s,kind,name)
    id = ccall(_mj(s,:mj_name2id),Cint,(_HANDLE,Cint,Cstring),s.model,kind,name)
    id >= 0 || throw(ArgumentError("missing G1 object $name"))
    return Int(id)
end
_state_size(s,mask) = Int(ccall(_mj(s,:mj_stateSize),Cint,(_HANDLE,Cuint),s.model,mask))
function _set_state!(s,values,mask)
    length(values) == _state_size(s,mask) || throw(DimensionMismatch("MuJoCo state size"))
    ccall(_mj(s,:mj_setState),Cvoid,(_HANDLE,_HANDLE,Ptr{Cdouble},Cuint),s.model,s.data,values,mask)
end
function _qv(s)
    x = Vector{Float64}(undef,71)
    ccall(_mj(s,:mj_getState),Cvoid,(_HANDLE,_HANDLE,Ptr{Cdouble},Cuint),s.model,s.data,x,6)
    all(isfinite,x) || error("nonfinite G1 state")
    return x
end
function _forward!(s)
    ccall(_mj(s,:mj_forward),Cvoid,(_HANDLE,_HANDLE),s.model,s.data)
end

# Match the G1 revision named by RPL's training config. The deployment
# scene carries an extra 2.5 kg on each wrist and uses an older trunk.
# These are the three changed principal inertias after fixed-link merging
# in holosoma 91647ee, data/robots/g1/g1_29dof_rev_1_0.xml. Both models
# already include the mass of the rubber hand in wrist_yaw_link.
const _REV1_INERTIALS = Dict(
    "waist_yaw_link" => (mass=0.214,pos="0.003494 0.000233 0.018034",
        quat="0.289697 0.591001 -0.337795 0.672821",diaginertia="0.000163531 0.000107714 0.000102205"),
    "waist_roll_link" => (mass=0.086,pos="0 2.3e-05 0",
        quat="0.5 0.5 -0.5 0.5",diaginertia="8.245e-06 7.079e-06 6.339e-06"),
    "torso_link" => (mass=7.818,pos="0.00203158 0.000339683 0.184568",
        quat="0.999803 -6.03319e-05 0.0198256 0.00131986",diaginertia="0.121847 0.109825 0.0273735"))

function _training_robot(xml)
    offsets = Dict("waist_roll_link"=>"-0.0039635 0 0.044","torso_link"=>"0 0 0",
                   "left_shoulder_pitch_link"=>"0.0039563 0.10022 0.24778",
                   "right_shoulder_pitch_link"=>"0.0039563 -0.10021 0.24778")
    # Keep the original fixed child frames for contact sensing but remove
    # their deployment-only loads before sampling domain randomization.
    inertials = copy(_REV1_INERTIALS)
    fixed = Set(["left_rubber_hand","right_rubber_hand",_SOLE_BODIES[1]...,_SOLE_BODIES[2]...])
    body = ""
    function edit(tag)
        if startswith(tag,"<body")
            body = _mjattr(tag,"name")
            haskey(offsets,body) && return _set_mjattr(tag,"pos",pop!(offsets,body))
        elseif startswith(tag,"<inertial")
            if body in fixed
                delete!(fixed,body)
                return """<inertial pos="0 0 0" mass="0" diaginertia="0 0 0"/>"""
            elseif haskey(inertials,body)
                for (key,value) in pairs(pop!(inertials,body))
                    tag = _set_mjattr(tag,string(key),value)
                end
            end
        elseif startswith(tag,"<mesh")
            name = _mjattr(tag,"name")
            name == "waist_support_link" && return ""
            haskey(_REV1_INERTIALS,name) && return _set_mjattr(tag,"file",name*"_rev_1_0.STL")
        elseif startswith(tag,"<geom")
            mesh = _mjattr(tag,"mesh")
            mesh == "waist_support_link" && return ""
            mesh in ("logo_link","head_link") && return _set_mjattr(tag,"pos","0.0039635 0 -0.044")
        elseif startswith(tag,"<site") && _mjattr(tag,"name") == "imu"
            return _set_mjattr(tag,"pos","-0.03959 -0.00224 0.14792")
        end
        return tag
    end
    out = replace(xml,r"<!--.*?-->|<(?:body|inertial|mesh|geom|site)\b[^>]*>"s => edit)
    isempty(offsets) && isempty(inertials) && isempty(fixed) ||
        throw(ArgumentError("incomplete G1 model for training"))
    return out
end

include("stone_geometry.jl")

# Build a temporary, relocatable scene. Match the official simulator's
# override of the XML's 2 ms time step by the 5 ms YAML setting.
function _scene(root,terrain)
    scene = checkpoint_paths(root).scene
    mesh = abspath(root,"thirdparty","holosoma","src","holosoma","holosoma","data","robots","g1","meshes")
    isdir(mesh) || throw(ArgumentError("missing Holosoma G1 meshes under $mesh"))
    mesh = replace(mesh,"&"=>"&amp;","\""=>"&quot;","<"=>"&lt;")
    robot = read(joinpath(dirname(scene),"g1_29dof_freebase.xml"),String)
    robot = replace(robot,r"meshdir=\"[^\"]+\""=>"meshdir=\"$mesh\"")
    if isnothing(terrain)
        xml = replace(read(scene,String),"timestep=\"0.002\""=>"timestep=\"0.005\"")
    else
        robot = _training_robot(robot)
        # Use an elliptic friction cone and increased tangential impedance
        # for the four 5 mm contact spheres on each training foot. A 10 ms
        # reference time equals two physics substeps (MuJoCo refsafe limit).
        # Terrain priority keeps the requested friction and contact time.
        # MuJoCo's first row is positive y. Each terrain has its own
        # vertical origin, including a negative pit floor under the stones.
        z = terrain.heights
        lo,hi = extrema(z)
        if lo == hi
            asset = ""
            geom = """<geom type="plane" size="0 0 0.05" pos="0 0 $lo" group="2" solref="0.01 1" priority="1"/>"""
        elseif terrain.kind === :stepping_stones_columns
            asset = ""
            geom = _stone_geometry(terrain)
        else
            data = join(vec(reverse(z;dims=2))," ")
            asset = """<asset><hfield name="tile" size="3.975 3.975 $(hi-lo) 0.1"
                         nrow="160" ncol="160" elevation="$data"/></asset>"""
            geom = """<geom type="hfield" hfield="tile" pos="-0.025 -0.025 $lo" group="2" solref="0.01 1" priority="1"/>"""
        end
        xml = """<mujoco><option timestep="0.005" iterations="50" solver="Newton" cone="elliptic" impratio="10"/>
                 <include file="g1_29dof_freebase.xml"/>$asset<worldbody>$geom</worldbody></mujoco>"""
    end
    return robot,xml
end

function _open_mujoco(library)
    # Unloading MuJoCo 3.3.7 on Linux leaves its native mesh cache behind.
    # Keep one mapping so subsequent worlds reuse it. Every Simulator still
    # balances its dlopen and frees both its data and model in close.
    Sys.islinux() || return Libdl.dlopen(library)
    flags = Libdl.RTLD_LAZY | Libdl.RTLD_DEEPBIND | Libdl.RTLD_LOCAL | Libdl.RTLD_NODELETE
    return Libdl.dlopen(library,flags)
end

function _compile_scene(s,path)
    # mj_loadXML would retain the last XML spec globally for mj_saveLastXML.
    # Compile our own spec and release it without affecting any other user.
    msg = zeros(UInt8,2048)
    spec = ccall(_mj(s,:mj_parseXML),_HANDLE,(Cstring,_HANDLE,Ptr{UInt8},Cint),
                 path,C_NULL,msg,length(msg))
    spec == C_NULL && error("MuJoCo XML: "*unsafe_string(pointer(msg)))
    try
        model = ccall(_mj(s,:mj_compile),_HANDLE,(_HANDLE,_HANDLE),spec,C_NULL)
        if model == C_NULL
            err = ccall(_mj(s,:mjs_getError),Cstring,(_HANDLE,),spec)
            error("MuJoCo model: "*(err == C_NULL ? "compile failed" : unsafe_string(err)))
        end
        return model
    finally
        ccall(_mj(s,:mj_deleteSpec),Cvoid,(_HANDLE,),spec)
    end
end

"""
    Simulator(root; library=ENV["MUJOCO_LIBRARY"], terrain=nothing)

Load the upstream sim2sim scene, or replace the course with a training tile.
The library must implement the double-precision MuJoCo 3.3 API.
"""
function Simulator(root; library=get(ENV,"MUJOCO_LIBRARY","libmujoco"),terrain=nothing,
                   preset=:expert,randomize=false,rng=Random.default_rng())
    robot,scene = _scene(root,terrain)
    if !isnothing(terrain)
        robot,scene = training_xml(robot,scene,terrain.kind;preset,randomize,rng)
    end
    s = Simulator(_open_mujoco(library),C_NULL,C_NULL,(;),Float64[],zeros(6,0),zeros(35),terrain,0)
    try
        version = ccall(_mj(s,:mj_version),Cint,())
        330 <= version < 340 || throw(ArgumentError("expected libmujoco 3.3.x, got $version"))
        _mj_is_double(s) || throw(ArgumentError("expected double-precision MuJoCo"))
        mktempdir() do dir
            write(joinpath(dir,"g1_29dof_freebase.xml"),robot)
            path = joinpath(dir,"scene.xml")
            write(path,scene)
            s.model = _compile_scene(s,path)
        end
        _state_size(s,2) == 36 && _state_size(s,4) == 35 && _state_size(s,32) == 35 ||
            throw(ArgumentError("expected free G1 with 35 controls"))
        for (i,name) in pairs(G1_JOINT_NAMES)
            _mj_id(s,3,name) == i || error("unexpected joint order at $name")
        end
        body(name) = _mj_id(s,1,name)
        pair(name) = (body("left_"*name),body("right_"*name))
        s.ids = (pelvis=body("pelvis"),torso=body("torso_link"),hands=pair("wrist_yaw_link"),
                 feet=pair("ankle_roll_link"),knees=pair("knee_link"))
        s.forces = zeros(6,_state_size(s,128)÷6)
        s.data = ccall(_mj(s,:mj_makeData),_HANDLE,(_HANDLE,),s.model)
        s.data == C_NULL && error("failed to create MuJoCo state")
        s.original = _qv(s)
        s.original[8:36] .= DEFAULT_ANGLES
        if !isnothing(terrain)
            s.original[1:3] .= (0,0,0.793+ground_height(terrain,0,0))
        end
        reset_sim!(s)
        finalizer(close,s)
        return s
    catch
        close(s)
        rethrow()
    end
end

function reset_sim!(s::Simulator; position=nothing, yaw=0)
    x = copy(s.original)
    if !isnothing(position)
        length(position)==3 && all(isfinite,position) || throw(ArgumentError("expected position"))
        x[1:3] .= position
    end
    isfinite(yaw) || throw(ArgumentError("expected yaw in radians"))
    x[4:7] .= (cos(yaw/2),0,0,sin(yaw/2))
    ccall(_mj(s,:mj_resetData),Cvoid,(_HANDLE,_HANDLE),s.model,s.data)
    fill!(s.controls,0)
    fill!(s.forces,0)
    _set_state!(s,x,6)
    _forward!(s)
    s.ticks = 0
    return sim_state(s)
end

function body_pose(s,id)
    0 <= id < size(s.forces,2) || throw(ArgumentError("invalid body index"))
    p,r,v = zeros(3),zeros(3,3),zeros(6)
    ccall(_mj(s,:mj_local2Global),Cvoid,
          (_HANDLE,Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Cint,UInt8),
          s.data,p,r,zeros(3),[1.,0,0,0],id,0)
    ccall(_mj(s,:mj_objectVelocity),Cvoid,(_HANDLE,_HANDLE,Cint,Cint,Ptr{Cdouble},Cint),
          s.model,s.data,1,id,v,0)
    return (position=p, rotation=permutedims(r), velocity=v[4:6], omega=v[1:3])
end

"""G1 state in motor order, with both free-base velocities expressed in world axes."""
function sim_state(s::Simulator)
    x = _qv(s)
    x[40:42] .= body_pose(s,s.ids.pelvis).omega
    return Float32.(x)
end

"""Execute four 200 Hz PD substeps. Forces are two world-frame wrist loads in N."""
function sim_step!(s::Simulator,action; forces=zeros(3,2),torques=zeros(3,2))
    targets = DEFAULT_ANGLES .+ 0.25f0 .* _motor_action(action)
    return sim_targets!(s,targets;forces,torques)
end

"""Drive the MuJoCo servos for one policy tick with absolute joint targets in radians."""
function sim_targets!(s::Simulator,targets; kp_level=1f0,forces=zeros(3,2),torques=zeros(3,2))
    size(targets)==(29,) && all(isfinite,targets) || throw(ArgumentError("invalid servo targets"))
    isfinite(kp_level) && kp_level >= 0 || throw(ArgumentError("invalid proportional gain"))
    size(forces)==(3,2) && all(isfinite,forces) || throw(ArgumentError("expected 3×2 hand loads"))
    size(torques)==(3,2) && all(isfinite,torques) || throw(ArgumentError("expected 3×2 wrist moments"))
    kp = kp_level == 1 ? MOTOR_KP : MOTOR_KP .* kp_level
    # The deployment MJCF and the training G1 revision have different motor ratings.
    limits = isnothing(s.terrain) ? _SIM_LIMITS : MOTOR_EFFORT
    for (i,id) in pairs(s.ids.hands)
        s.forces[1:3,id+1] .= forces[:,i]
        s.forces[4:6,id+1] .= torques[:,i]
    end
    _set_state!(s,s.forces,128)
    for _ in 1:4
        x = _qv(s)
        @views s.controls[7:end] .= clamp.(kp .* (targets .- x[8:36]) .- MOTOR_KD .* x[43:71],
                                           .-limits,limits)
        _set_state!(s,s.controls,32)
        ccall(_mj(s,:mj_step),Cvoid,(_HANDLE,_HANDLE),s.model,s.data)
    end
    _forward!(s)
    s.ticks += 1
    return sim_state(s)
end

# The official 240×135 -> 48×27 bicubic resize has integer source centres
# (factor five). Cast just those rays, including visible robot geometries.
function _camera_rays()
    f = 13.5/tand(69/2)
    v = [(x-24.5)/f for x in 1:48, y in 1:27]
    u = [(13.5-y+0.5)/f for x in 1:48, y in 1:27]
    rays = permutedims(hcat(vec(v),vec(u),-ones(length(v))))
    return rays ./ sqrt.(sum(abs2,rays;dims=1))
end
const _RAYS = _camera_rays()
function sim_depth(s::Simulator)
    torso = body_pose(s,s.ids.torso)
    output = zeros(Float32,48,27,2)
    n = size(_RAYS,2)
    ids,dist = zeros(Cint,n),zeros(n)
    for (i,sign) in enumerate((1,-1))
        offset = i==1 ? [0.15,0.06,0.02] : [-0.13,-0.06,0.02]
        origin = torso.position + torso.rotation*offset
        a,b = sincos(-0.2618sign)
        c,d = sincos(-1.57sign)
        rays = torso.rotation*[b 0 a;0 1 0;-a 0 b]*[d -c 0;c d 0;0 0 1]*_RAYS
        ccall(_mj(s,:mj_multiRay),Cvoid,
              (_HANDLE,_HANDLE,Ptr{Cdouble},Ptr{Cdouble},Ptr{UInt8},UInt8,Cint,Ptr{Cint},Ptr{Cdouble},Cint,Cdouble),
              s.model,s.data,origin,rays,UInt8[1,1,1,0,0,0],1,-1,ids,dist,n,5.)
        for j in 1:n
            output[(i-1)*n+j] = dist[j] < 0 ? 2.0 : clamp(-dist[j]*_RAYS[3,j],0.1,2.0)
        end
    end
    return output
end
