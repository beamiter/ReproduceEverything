"""Load one of the three unmodified, bundled Unitree TorchScript exports."""
function load_policy(robot::Symbol)
    p = load_policy(policy_path(robot))
    p.robot === robot || throw(ArgumentError("expected $robot weights, got $(p.robot)"))
    return p
end

"""One recurrent controller. Policies can be shared, but memory and commands are per robot."""
mutable struct Controller
    const cfg::ControlConfig
    const policy::Policy
    const memory::Memory
    const observation::Vector{Float32}
    const action::Vector{Float32}
    const target::Vector{Float32}
    const torque::Vector{Float64}
    counter::Int
end

function Controller(policy::Policy)
    c = config(policy.robot)
    return Controller(c,policy,Memory(policy),zeros(Float32,c.nobs),zeros(Float32,c.n),
                      copy(c.default_angles),zeros(c.n),0)
end
Controller(robot::Symbol) = Controller(load_policy(robot))

function reset!(c::Controller)
    reset!(c.memory)
    fill!(c.observation,0)
    fill!(c.action,0)
    copyto!(c.target,c.cfg.default_angles)
    fill!(c.torque,0)
    c.counter = 0
    return c
end

"""Advance the policy at a 50 Hz measurement boundary, without stepping a simulator."""
function update!(c::Controller,qpos,qvel,command=c.cfg.cmd_init)
    counter = c.counter+c.cfg.decimation
    observe!(c.observation,c.cfg,qpos,qvel,c.action,command,counter)
    act!(c.action,c.memory,c.policy,c.observation)
    targets!(c.target,c.cfg,c.action)
    c.counter = counter
    return c
end

function _advance_pd!(s::Simulator,c::Controller,command)
    s.robot === c.cfg.robot || throw(ArgumentError("controller and scene must match"))
    isapprox(sim_time(s),c.counter*c.cfg.dt;atol=1e-9,rtol=1e-9) ||
        throw(ArgumentError("simulation and policy clocks differ, reset both before restarting"))
    command isa Union{Tuple,AbstractVector} || throw(ArgumentError("expected a velocity triple"))
    length(command) == 3 || throw(DimensionMismatch("expected three command components"))
    all(v -> v isa Real && isfinite(Float32(v)*2f0),command) ||
        throw(ArgumentError("invalid velocity command"))
    state = sim_state(s)
    for substep in 1:c.cfg.decimation
        pd!(c.torque,c.cfg,c.target,state.qpos,state.qvel)
        physics_step!(s,c.torque)
        state = sim_state(s)
    end
    return state
end

"""
    step!(sim, controller, command)

Apply ten PD steps at 500 Hz, then compute the action held for the *next*
interval. The first interval uses the configured posture, not an LSTM sample.
Returns the measured free-base state at the policy boundary.
"""
function step!(s::Simulator,c::Controller,command=c.cfg.cmd_init)
    state = _advance_pd!(s,c,command)
    update!(c,state.qpos,state.qvel,command)
    return state
end

function _yaw(q)
    w,x,y,z = q[4],q[5],q[6],q[7]
    return atan(2*(w*z+x*y),1-2*(y*y+z*z))
end

_tilt(q) = acosd(clamp(1-2*(q[5]^2+q[6]^2),-1,1))

"""
    rollout(sim, controller; ticks=3000, command=controller.cfg.cmd_init, heading_gain=0, lookahead=0, sample=nothing)

Reset both states and run `ticks` control cycles. A command is a constant
(vx,vy,yaw_rate) or a function of the one-based cycle. A nonzero heading
gain adds a bounded yaw-rate correction to the nominal command. For a constant
forward command, a positive lookahead in metres aims at a point on the initial
line using the simulator's world position. Both extensions are off by default.
`sample(tick,state,controller)` runs after inference. Copy controller buffers
if retaining them beyond this callback.
"""
function rollout(s::Simulator,c::Controller; ticks::Int=3000,command=c.cfg.cmd_init,
                 heading_gain::Real=0,lookahead::Real=0,sample=nothing)
    ticks > 0 || throw(ArgumentError("expected positive tick count"))
    isfinite(heading_gain) && heading_gain >= 0 || throw(ArgumentError("invalid heading gain"))
    isfinite(lookahead) && lookahead >= 0 || throw(ArgumentError("invalid lookahead"))
    if lookahead > 0
        heading_gain > 0 && command isa Union{Tuple,AbstractVector} && length(command)==3 &&
            command[1] > 0 && iszero(command[2]) && iszero(command[3]) ||
            throw(ArgumentError("line tracking requires heading feedback and a constant forward command"))
    end
    s.robot === c.cfg.robot || throw(ArgumentError("controller and scene must match"))
    reset!(s)
    reset!(c)
    dt = c.cfg.dt*c.cfg.decimation
    q = sim_state(s).qpos
    start = q[1:3]
    min_z,peak_tilt = q[3],_tilt(q)
    yaw = reference = _yaw(q)
    sin0,cos0 = sincos(yaw)
    lateral(q) = cos0*(q[2]-start[2])-sin0*(q[1]-start[1])
    squared = distance = turn = max_lateral = 0.0
    for t in 1:ticks
        cmd = command isa Function ? command(t) : command
        # Use the same post-physics sample for guidance and policy input.
        state = _advance_pd!(s,c,cmd)
        prev = q
        q = state.qpos
        ψ = _yaw(q)
        turn += rem2pi(ψ-yaw,RoundNearest)
        yaw = ψ
        actual = if iszero(heading_gain)
            cmd
        else
            offset = iszero(lookahead) ? 0.0 : atan(-lateral(q),lookahead)
            yaw_error = rem2pi(reference+offset-yaw,RoundNearest)
            (cmd[1],cmd[2],cmd[3]+clamp(heading_gain*yaw_error,-0.5,0.5))
        end
        update!(c,q,state.qvel,actual)
        reference += cmd[3]*dt
        max_lateral = max(max_lateral,abs(lateral(q)))
        min_z = min(min_z,q[3])
        peak_tilt = max(peak_tilt,_tilt(q))
        distance += hypot(q[1]-prev[1],q[2]-prev[2])
        sn,cs = sincos(yaw)
        vx,vy = state.qvel[1],state.qvel[2]
        squared += (cs*vx+sn*vy-cmd[1])^2 + (cs*vy-sn*vx-cmd[2])^2
        isnothing(sample) || sample(t,state,c)
    end
    return (;robot=s.robot,ticks,physics_steps=c.counter,seconds=sim_time(s),
            start,finish=q[1:3],displacement=q[1:3]-start,distance,
            min_z,peak_tilt_deg=peak_tilt,turn_rad=turn,velocity_rmse=sqrt(squared/ticks),
            max_lateral,heading_gain,lookahead)
end
