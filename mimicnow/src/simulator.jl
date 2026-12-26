export Simulator, scene, reset!, advance!, evaluate, save_replay, asset_root, g1_root, checkpoint

asset_root() = get(ENV,"MIMICNOW_ROOT",normpath(@__DIR__,"..","assets"))
g1_root(root=asset_root()) = joinpath(root,"data","g1_description")
checkpoint(seed::Integer=0;root=asset_root()) = joinpath(root,"checkpoints","mimicnow_seed$seed.pt")

# Optional oriented boxes use the metric center, half-extents and yaw in Holosoma's report.
function _box_geom(i,b)
    p,h,yaw = Float64.(b.center),Float64.(b.half),Float64(b.yaw)
    length(p)==length(h)==3 && all(isfinite,p) && all(isfinite,h) && all(>(0),h) && isfinite(yaw) ||
        throw(ArgumentError("invalid terrain box"))
    """<geom name="box$i" type="box" pos="$(join(p,' '))" size="$(join(h,' '))"
             quat="$(cos(yaw/2)) 0 0 $(sin(yaw/2))"/>"""
end

"""Build a CPU MuJoCo replica from the released Unitree MJCF with implicit PD drives."""
function scene(root=asset_root();boxes=())
    terrain = join(_box_geom(i,b) for (i,b) in enumerate(boxes))
    dir = abspath(g1_root(root))
    xml = read(joinpath(dir,"g1_29dof.xml"))
    bytes2hex(sha256(xml)) == "a9922c0d522d0a3feb23699d32d3e92ce5e831c0bfb917f985cb8a9d21518737" ||
        error("unknown G1 model")
    path = replace(dir,"&"=>"&amp;","\""=>"&quot;","<"=>"&lt;")
    xml = replace(String(xml),"meshdir=\"./\""=>"meshdir=\"$path/\"",
        "<worldbody>"=>"""<option timestep="0.005" integrator="implicitfast" cone="pyramidal"/>
        <worldbody><geom name="floor" type="plane" size="0 0 .01" friction="1 .005 .0001"/>$terrain""")
    drives = IOBuffer()
    for (i,j) in enumerate(G1_JOINT_NAMES)
        tag = "<joint name=\"$j\""
        xml = replace(xml,tag=>"$tag armature=\"$(ARMATURE[i])\"")
        println(drives,"""<position name="$j" joint="$j" kp="$(KP[i])" kv="$(KD[i])"/>""")
    end
    replace(xml,"</mujoco>"=>"<actuator>$(String(take!(drives)))</actuator></mujoco>")
end

const MJ = Ptr{Cvoid}
mutable struct Simulator
    lib::MJ
    model::MJ
    data::MJ
end
function _mj(s,name)
    s.lib == C_NULL && error("closed simulator")
    Libdl.dlsym(s.lib,name)
end
function Base.close(s::Simulator)
    s.lib == C_NULL && return
    s.data != C_NULL && ccall(_mj(s,:mj_deleteData),Cvoid,(MJ,),s.data)
    s.model != C_NULL && ccall(_mj(s,:mj_deleteModel),Cvoid,(MJ,),s.model)
    Libdl.dlclose(s.lib)
    s.lib = s.model = s.data = C_NULL
    nothing
end
function Simulator(;root=asset_root(),library=get(ENV,"MUJOCO_LIBRARY","libmujoco"),boxes=())
    xml = scene(root;boxes)
    s = Simulator(Libdl.dlopen(library),C_NULL,C_NULL)
    try
        version = ccall(_mj(s,:mj_version),Cint,())
        330 <= version < 340 || throw(ArgumentError("expected MuJoCo 3.3.x, got $version"))
        mktempdir() do dir
            path = joinpath(dir,"g1.xml")
            write(path,xml)
            err = zeros(UInt8,2048)
            s.model = ccall(_mj(s,:mj_loadXML),MJ,(Cstring,MJ,Ptr{UInt8},Cint),
                            path,C_NULL,err,length(err))
            s.model == C_NULL && error(unsafe_string(pointer(err)))
        end
        count(mask) = ccall(_mj(s,:mj_stateSize),Cint,(MJ,Cuint),s.model,mask)
        (count(2),count(4),count(32)) == (36,35,29) || error("unexpected G1 model layout")
        for (i,name) in enumerate(G1_JOINT_NAMES), (kind,id) in ((3,i),(19,i-1))
            found = ccall(_mj(s,:mj_name2id),Cint,(MJ,Cint,Cstring),s.model,kind,name)
            found == id || error("wrong joint order for $name")
        end
        s.data = ccall(_mj(s,:mj_makeData),MJ,(MJ,),s.model)
        s.data == C_NULL && error("cannot allocate MuJoCo data")
        finalizer(close,s)
    catch
        close(s)
        rethrow()
    end
end

function _read_state(s::Simulator)
    x = Vector{Float64}(undef,71)
    ccall(_mj(s,:mj_getState),Cvoid,(MJ,MJ,Ptr{Cdouble},Cuint),s.model,s.data,x,6)
    from_mujoco(x)
end
function reset!(s::Simulator,start)
    x = Float64.(to_mujoco(start))
    length(x)==71 && all(isfinite,x) || throw(ArgumentError("invalid starting state"))
    ccall(_mj(s,:mj_resetData),Cvoid,(MJ,MJ),s.model,s.data)
    ccall(_mj(s,:mj_setState),Cvoid,(MJ,MJ,Ptr{Cdouble},Cuint),s.model,s.data,x,6)
    ccall(_mj(s,:mj_forward),Cvoid,(MJ,MJ),s.model,s.data)
    _read_state(s)
end
function advance!(s::Simulator,a)
    target = Float64.(action_target(a))
    ccall(_mj(s,:mj_setState),Cvoid,(MJ,MJ,Ptr{Cdouble},Cuint),s.model,s.data,target,32)
    for _ in 1:4
        ccall(_mj(s,:mj_step),Cvoid,(MJ,MJ),s.model,s.data)
    end
    _read_state(s)
end

function _initial(ref,clearance)
    q = clamp.(ref.q,QMIN,QMAX)
    isnothing(clearance) || separate_legs!(clearance,q)
    (;ref...,q)
end

"""Run a single episode. Reset the observation history, keeping the last action for carried starts."""
function evaluate(sim::Simulator, actor, frames; clearance=nothing, curriculum=nothing,
                  clip=1, plan=nothing, noise=0., rng=Random.default_rng())
    length(frames) >= 2 || throw(ArgumentError("at least two frames required"))
    noise >= 0 && isfinite(noise) || throw(ArgumentError("invalid exploration noise"))
    first, last = isnothing(plan) ? (1,length(frames)) : (plan.frame,plan.deadline)
    if !isnothing(plan)
        isnothing(curriculum) && throw(ArgumentError("reset plan needs a curriculum"))
        clip = plan.clip
    end
    1 <= first < last <= length(frames) || throw(ArgumentError("invalid reset interval"))
    carried = isnothing(plan) ? nothing : plan.carried
    if isnothing(carried)
        x = reset!(sim,_initial(frames[first],first==1 ? clearance : nothing))
        history,prev = ActorHistory(),zeros(Float32,29)
    else
        x = reset!(sim,_initial(carried.state,nothing))
        history,prev = ActorHistory(),copy(carried.action)
    end
    initial_action = copy(prev)
    initial_margin = termination_margin(x.p[3]-frames[first].p[3],x.R[3,3]-frames[first].R[3,3])
    states,actions = [x],Vector{Float32}[]
    rewards,errors,margins = Float64[],Float64[],Float64[]
    for f in first:last-1
        push!(history,actor_observation(x,prev,frames[f].R))
        a = actor_action(actor,history,actor_goal(frames,f))
        noise > 0 && (a .+= noise .* randn(rng,29))
        isnothing(curriculum) || clamp!(a,-20,20)
        x = advance!(sim,a)
        z = tracking_reward(x,frames[f+1],a,prev)
        push!(actions,a)
        push!(states,x)
        push!(rewards,z.reward)
        push!(errors,z.body_rmse)
        push!(margins,z.margin)
        prev = a
        if !isnothing(curriculum)
            source = isnothing(plan) ? clip : plan
            done = observe_step!(curriculum,source,f,z.margin;track=z.track,
                                 state=(;state=x,action=a))
            done && break
        end
        z.failed && break
    end
    n = length(actions)
    budget = (isnothing(plan) ? last : plan.deadline)-first
    # The published evaluator samples the margin before acting, then floors failed clips at 1.
    failed = margins[end]>1
    peak_margin = max(initial_margin,maximum(view(margins,1:n-1);init=0.),Float64(failed))
    stats = (; first, steps=n, requested=budget, failed, peak_margin,
             norm_return=sum(rewards)/(5DT*budget), body_rmse=sqrt(mean(abs2,errors)))
    (; stats, states, actions, initial_action, rewards, errors, margins, reference=frames[first:first+n],
       lookahead=frames[first+n+1:min(first+n+9,length(frames))])
end

"""Save the real simulator transitions for independent checking, rendering and learning."""
function save_replay(path,run)
    npzwrite(path,Dict("states"=>stack(state_row,run.states;dims=1),
                       "reference"=>stack(state_row,run.reference;dims=1),
                       "initial_action"=>run.initial_action,
                       "lookahead"=>isempty(run.lookahead) ? zeros(0,76) : stack(state_row,run.lookahead;dims=1),
                       "actions"=>stack(run.actions;dims=1),"rewards"=>run.rewards,
                       "margins"=>run.margins,"errors"=>run.errors))
end
