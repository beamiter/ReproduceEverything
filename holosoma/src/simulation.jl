const DEFAULT_ROOT = normpath(@__DIR__,"..","assets")
const MJ = Ptr{Cvoid}
const ROBOT_HASH = (g1="30095c9b812e74e417a7195993b9e1823ff891151141f2dbf411f417b1dab42a",
                    t1="1ed4354ae9db9794d5e10c4a6d6a17f19bd1a77abf10d0602b2ebf5e2c3b5b83")
function scene(root,robot;terrain=:flat)
    dir = abspath(root,"src/holosoma/holosoma/data/robots",String(robot))
    bytes = read(joinpath(dir,"$(robot)_29dof.xml"))
    bytes2hex(sha256(bytes)) == ROBOT_HASH[robot] || error("unexpected $robot MJCF")
    mesh = replace(joinpath(dir,"meshes/"),"&"=>"&amp;","\""=>"&quot;","<"=>"&lt;")
    # Keep the robot's explicit contact pairs and actuator limits.
    replace(String(bytes), r"meshdir=\"[^\"]*\"" => "meshdir=\"$mesh\"",
            "<worldbody>"=>"""<option timestep="0.005"/><worldbody>
            <geom name="floor" size="0 0 0.01" type="plane" group="2"/>$(_obstacles(root,robot,terrain))""")
end

"""Headless 200 Hz MuJoCo 3.3.x environment. Owns one model and data pair."""
mutable struct Simulator
    policy::Policy
    lib::MJ
    model::MJ
    data::MJ
    terrain::Symbol
    spawn::NTuple{3,Float64}
end
function _fn(s,name)
    s.lib != C_NULL || throw(ArgumentError("simulator closed"))
    Libdl.dlsym(s.lib,name)
end
function Base.close(s::Simulator)
    s.lib == C_NULL && return
    s.data != C_NULL && ccall(_fn(s,:mj_deleteData),Cvoid,(MJ,),s.data)
    s.model != C_NULL && ccall(_fn(s,:mj_deleteModel),Cvoid,(MJ,),s.model)
    Libdl.dlclose(s.lib)
    s.lib = s.data = s.model = C_NULL
    nothing
end

function Simulator(p::Policy;root=get(ENV,"HOLOSOMA_ROOT",DEFAULT_ROOT),
                   library=get(ENV,"MUJOCO_LIBRARY","libmujoco"),terrain=:flat,spawn=nothing)
    xml = scene(root,p.robot;terrain)
    if isnothing(spawn)
        spawn = terrain === :climb ? climb_start(root) : (0.,0.,0.)
    end
    _check(spawn,3)
    spawn = Tuple(Float64.(spawn))
    mktempdir() do dir
        path = joinpath(dir,"scene.xml")
        write(path,xml)
        _load_mjcf(p,path,library;actuated=true,terrain,spawn)
    end
end

# The retargeting model has the same free base and 29 joints, but no PD controller.
function _load_mjcf(p,path,library;actuated,terrain=:flat,spawn=(0.,0.,0.))
    s = Simulator(p,Libdl.dlopen(library),C_NULL,C_NULL,terrain,spawn)
    try
        version = ccall(_fn(s,:mj_version),Cint,())
        330 <= version < 340 || throw(ArgumentError("expected MuJoCo 3.3.x, got $version"))
        err = zeros(UInt8,1024)
        s.model = ccall(_fn(s,:mj_loadXML),MJ,(Cstring,MJ,Ptr{UInt8},Cint),
                        path,C_NULL,err,length(err))
        s.model == C_NULL && error(unsafe_string(pointer(err)))
        count(mask) = ccall(_fn(s,:mj_stateSize),Cint,(MJ,Cuint),s.model,mask)
        (count(2),count(4)) == (36,35) || error("unexpected MJCF layout")
        if actuated
            count(32) == 29 || error("unexpected actuator count")
            for (i,name) in enumerate(p.names), (kind,idx) in ((3,i),(19,i-1))
                id = ccall(_fn(s,:mj_name2id),Cint,(MJ,Cint,Cstring),s.model,kind,name)
                id == idx || error("wrong joint or actuator order: $name")
            end
        end
        s.data = ccall(_fn(s,:mj_makeData),MJ,(MJ,),s.model)
        s.data == C_NULL && error("mj_makeData failed")
        actuated && reset!(s)
        finalizer(close,s)
    catch
        close(s)
        rethrow()
    end
end
function state(s::Simulator)
    x = Vector{Float64}(undef,71)
    ccall(_fn(s,:mj_getState),Cvoid,(MJ,MJ,Ptr{Cdouble},Cuint),s.model,s.data,x,6)
    all(isfinite,x) || error("nonfinite simulation state")
    x
end
function _place!(s,x::Vector{Float64})
    _check(x,71)
    abs(norm(x[4:7])-1) < 1e-6 || throw(ArgumentError("expected a unit quaternion"))
    ccall(_fn(s,:mj_setState),Cvoid,(MJ,MJ,Ptr{Cdouble},Cuint),s.model,s.data,x,6)
    ccall(_fn(s,:mj_forward),Cvoid,(MJ,MJ),s.model,s.data)
    x
end
function reset!(s::Simulator;initial=nothing)
    ccall(_fn(s,:mj_resetData),Cvoid,(MJ,MJ),s.model,s.data)
    if !isnothing(initial)
        return _place!(s,Vector{Float64}(initial))
    end
    x = state(s)
    x[1],x[2],heading = s.spawn
    x[4:7] = [cos(heading/2),0.,0.,sin(heading/2)]
    x[3] = s.policy.robot == :g1 ? .757 : .676
    x[8:36] = home(s.policy)
    _place!(s,x)
end

"""Hold one joint target for four physics steps, recomputing torques at every substep."""
function advance!(s::Simulator,target::AbstractVector)
    _check(target,29)
    x = state(s)
    for _ in 1:4
        τ = s.policy.kp .* (target .- x[8:36]) .- s.policy.kd .* x[43:71]
        ccall(_fn(s,:mj_setState),Cvoid,(MJ,MJ,Ptr{Cdouble},Cuint),s.model,s.data,τ,32)
        ccall(_fn(s,:mj_step),Cvoid,(MJ,MJ),s.model,s.data)
        x = state(s)
    end
    x
end
_fell(x) = x[3] < .38 || _rotation(x[4:7])[3,3] < 0.3

"""Closed-loop evaluation. Commands and frame numbers start at zero. Terminal state is never reset."""
function rollout(s::Simulator; start_frame=0, steps=tracking(s.policy) ? size(s.policy.clip,2)-start_frame : 500,
                 command=t->ZERO_CMD, initial=nothing, record=nothing)
    steps > 0 || throw(ArgumentError("positive rollout length required"))
    p = s.policy
    c = Controller(p;start_frame)
    x = reset!(s;initial)
    start = x[1:3]
    low = x[3]
    vel2 = zeros(3)
    angle2 = joint2 = 0.
    fell = false
    for t in 0:steps-1
        cmd = command(t)
        out = control!(c,x,cmd)
        next = advance!(s,out.target)
        if tracking(p)
            k = _frame(c)
            joint2 += sum(abs2,next[8:36] - p.clip[1:29,k])/29
            R = _torso(next)' * _rz(c.yaw_delta) * _ref_rot(p,k)
            angle2 += acos(clamp((tr(R)-1)/2,-1.,1.))^2
        else
            velocity = _rz(_yaw(_rotation(next[4:7])))' * next[37:39]
            vel2 .+= abs2.([velocity[1],velocity[2],next[42]] .- collect(cmd))
        end
        isnothing(record) || record(t,x,cmd,out,next)
        x = next
        low = min(low,x[3])
        fell = _fell(x)
        fell && break
    end
    n = c.tick
    basic = (policy=p.name,sha256=p.sha256,steps=n,requested=steps,seconds=n/50,
             fell,minimum_height=low,displacement=x[1:3]-start)
    tracking(p) ? (;basic...,start_frame,motion_sha256=motion_sha256(p),joint_rmse=sqrt(joint2/n),torso_rmse=sqrt(angle2/n)) :
                  (;basic...,velocity_rmse=sqrt.(vel2./n))
end
