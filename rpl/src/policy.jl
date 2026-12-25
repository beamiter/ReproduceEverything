"""One online G1 controller. Never share history between robots or episodes."""
struct DepthPolicy{S,W}
    student::S
    history::ObservationHistory
    delay::DepthDelay
    previous::Vector{Float32}
    workspace::W
end
DepthPolicy(s::Student,h::ObservationHistory,d::DepthDelay,a::Vector{Float32}) =
    DepthPolicy(s,h,d,a,StudentWorkspace())
DepthPolicy(s::Student; delay=1,names=G1_JOINT_NAMES) =
    DepthPolicy(s,ObservationHistory(names),DepthDelay(;delay),zeros(Float32,29))

function reset_policy!(p::DepthPolicy)
    reset_history!(p.history;clear=true)
    reset_depth!(p.delay)
    fill!(p.previous,0)
    return p
end

"""
    control!(policy, x, command, depth=nothing)

One 50 Hz control tick. Supply a 48×27×2 metric depth pair at 10 Hz,
starting at tick zero. The first captured pair also fills the delay line.
Call during standby to warm up the histories without applying targets.
"""
function control!(p::DepthPolicy,x,cmd::Command,depth=nothing;local_angular=false)
    capture = p.history.tick % 5 == 0
    capture == !isnothing(depth) || throw(ArgumentError("supply a depth pair on camera ticks only"))
    frame = if capture
        size(depth)==(48,27,2) && all(isfinite,depth) || throw(ArgumentError("invalid depth pair"))
        if p.history.tick == 0
            for i in axes(p.delay.frames,4)
                p.delay.frames[:,:,:,i] .= depth
            end
        end
        delay_depth!(p.delay,depth)
    end
    obs = observe!(p.history,x,cmd,p.previous,frame;local_angular)
    pred = student_action!(similar(p.previous),p.workspace,p.student,obs.actor_state_obs,
                           obs.perception_obs,obs.command_lin_vel_obs)
    action = _motor_action(pred)
    p.previous .= action
    return (;action,targets=joint_targets(p.history,action),obs)
end

function control!(p::DepthPolicy,s::Simulator,cmd::Command)
    p.history.order == 1:29 || throw(ArgumentError("simulator uses G1 motor order"))
    frame = p.history.tick % 5 == 0 ? sim_depth(s) : nothing
    return control!(p,sim_state(s),cmd,frame)
end

"""Run a sequence of 50 Hz commands. The optional callback observes each step."""
function simulate(s::Simulator,student::Student,commands; warmup=15,callback=nothing,delay=1)
    warmup >= 0 || throw(ArgumentError("invalid warmup"))
    policy = DepthPolicy(student;delay)
    for _ in 1:warmup
        control!(policy,s,Command())
    end
    initial = sim_state(s)
    x = initial
    completed = 0
    peak_tilt = 0.0
    for command in commands
        output = control!(policy,s,command)
        x = sim_step!(s,output.action)
        tilt = acosd(clamp(1-2*(x[5]^2+x[6]^2),-1,1))
        peak_tilt = max(tilt,peak_tilt)
        isnothing(callback) || callback(s,output,x)
        tilt > 60 && break
        completed += 1
    end
    return (;completed, peak_tilt,initial=initial[1:3],final=x[1:3], displacement=x[1:3]-initial[1:3])
end

"""Gamepad, 30 Hz arm IK and a 50 Hz student sharing a single G1 stream."""
mutable struct OperatorPolicy{P}
    policy::P
    pad::Teleop
    init_count::Int
end
OperatorPolicy(student::Student;delay=1) = OperatorPolicy(DepthPolicy(student;delay),Teleop(),0)

"""
    operator_step!(controller, state, latest_depth; key="", ly=0, rx=0, ...)

Poll one gamepad event and evaluate the policy, including while stopped.
Supply the latest metric depth pair or a zero-argument capture function
(called only on camera ticks). For asynchronous sources, pass the age of
the latest pair in seconds and the producer status. A fault blocks the
policy immediately, and starting again requires a fresh start command.
The returned `targets` are the gated servo command, `prediction` is the
network output before gating. The state must be in G1 motor order.
"""
function operator_step!(c::OperatorPolicy,x,latest_depth; key="",lx=0,ly=0,rx=0,
                        stale_s=0,failed=false,local_angular=false)
    size(x)==(71,) && all(isfinite,x) || throw(ArgumentError("invalid G1 state"))
    stale_s >= 0 || throw(ArgumentError("invalid depth age"))
    p,pad = c.policy,c.pad
    init = key=="A+X" && !(key in pad.held)
    command = gamepad_step!(pad,x[23:36];key,lx,ly,rx,history=p.history)
    if pad.mode === :active && (failed || stale_s > 0.5)
        button!(pad,"A+X";history=p.history)
        init = true
    end
    init && (c.init_count = 0)
    depth = if p.history.tick % 5 == 0
        latest_depth isa Function ? latest_depth() : latest_depth
    end
    prediction = control!(p,x,command,depth;local_angular)
    targets = if pad.mode === :active
        prediction.targets
    elseif pad.mode === :init
        q = x[8:36]
        blend = c.init_count / 500
        c.init_count = min(500,c.init_count+1)
        q .+ blend .* (DEFAULT_ANGLES .- q)
    else
        x[8:36]
    end
    return (;mode=pad.mode,stale=failed || stale_s > 0.25,command,prediction,targets,kp_level=pad.kp_level)
end

"""Apply a controller tick in simulation. Suppress actuation for stationary warmup."""
function operator_step!(c::OperatorPolicy,s::Simulator; advance=true,kwargs...)
    x = sim_state(s)
    out = operator_step!(c,x,()->sim_depth(s);kwargs...)
    state = advance ? sim_targets!(s,out.targets;kp_level=out.kp_level) : x
    return (;out...,state)
end
