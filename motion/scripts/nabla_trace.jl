#!/usr/bin/env julia
module NablaTrace

using MotionControl, LinearAlgebra, JSON3, SHA
const SM = SuperMimic
const NE = NablaEngine
const HELP = """
Usage: julia --project=motion motion/scripts/nabla_trace.jl [--engine native|mujoco] [--fps 60]
       G1.xml OUT.json POLICY.jls CLIP.npz

Replay one trusted NablaMimic checkpoint on one G1 motion with joint_names.
The default engine is native. The first frame initializes the simulator.
Each row pairs one action with the resulting state and its target frame.
Cumulative normalized_return always uses the full requested horizon.
COM and ankle measurements use the same G1 geometry for both engines.
"""

function options(args)
    paths = String[]
    engine = fps = nothing
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in ("--engine","--fps")
            i += 1
            i <= length(args) && !startswith(args[i],"--") || error("missing value for $arg")
            if arg == "--engine"
                isnothing(engine) || error("duplicate --engine")
                engine = args[i]
                engine in ("native","mujoco") || error("--engine expects native or mujoco")
            else
                isnothing(fps) || error("duplicate --fps")
                fps = parse(Int,args[i])
                fps > 0 || error("--fps must be positive")
            end
        else
            startswith(arg,"--") && error("unknown option $arg")
            push!(paths,arg)
        end
        i += 1
    end
    length(paths) == 4 || error(HELP)
    xml,out,checkpoint,clip = paths
    (ispath(out) || islink(out)) && error("choose a fresh output path")
    all(isfile,(xml,checkpoint,clip)) || error("missing XML, checkpoint or motion file")
    return (; xml,out,checkpoint,clip,engine=something(engine,"native"),fps=something(fps,60))
end

function ankles(model)
    return map(("left","right")) do side
        j = findfirst(==(side * "_ankle_roll_joint"),model.joint_names)
        isnothing(j) && error("missing $side ankle roll joint")
        model.task.skeleton.joint_bodies[j]
    end
end

# World XY displacement from the midpoint of the two ankle frames. This
# kinematic reference is defined in flight too. Foot gaps are geometric
# measurements, not contact forces or a center of pressure.
function support(model, feet, x)
    s = Float64.(x)
    normalize!(view(s,4:7))
    d = NE.dynamics(model,s)
    v = view(s,model.task.joints+8:length(s))
    com = NE.centroidal(d,v)
    centers = map(b -> NE.point_motion(d.frames,b,(0.,0.,0.),v).position,feet)
    mid = (centers[1] + centers[2])/2
    gaps = map(feet) do b
        gap(p) = NE.point_motion(d.frames,b,p.point,v).position[3] - p.radius - model.contact.ground
        g = minimum((gap(p) for p in model.contacts if p.body == b); init=Inf)
        isfinite(g) ? g : nothing
    end
    return (; com_m=com.position, com_velocity_m_s=com.velocity,
        ankle_midpoint_m=mid, com_from_ankles_xy_m=(com.position-mid)[1:2],
        left_foot_gap_m=gaps[1], right_foot_gap_m=gaps[2])
end

function measurements(model,feet,x,reference)
    n = model.task.joints
    # Match the projected-gravity component used by SM.tracking_reward.
    up(s) = -SM._sm_gravity(SM._sm_unitquat(reshape(s[4:7],4,1)))[3]
    vertical, desired = up(x), up(reference)
    tilt(u) = acosd(clamp(Float64(u),-1,1))
    joints = Float64.(x[8:7+n]) - reference[8:7+n]
    omega = x[11+n:13+n]
    return (; height_m=x[3], reference_height_m=reference[3],
        height_error_m=abs(x[3]-reference[3]), tilt_deg=tilt(vertical),
        reference_tilt_deg=tilt(desired), up_dot=vertical, up_error=abs(vertical-desired),
        joint_rmse_rad=norm(joints)/sqrt(n), joint_max_error_rad=maximum(abs,joints),
        root_omega_rad_s=omega, angular_speed_rad_s=norm(omega),
        support(model,feet,x)...)
end

function fall_reason(task,metrics)
    low = metrics.height_error_m >= task.height_threshold
    tilted = metrics.up_error >= task.orientation_threshold
    return low && tilted ? :height_and_tilt : low ? :height : tilted ? :tilt : :none
end

"""Replay one clip, stopping at the same first failure as Mimic.evaluate!."""
function trace!(env,model,policy,library)
    task, p = env.task, policy.base
    env.joint_names == model.joint_names || error("engine joint order mismatch")
    Mimic.XLA.canonical(policy.method) == :nablamimic || error("expected a NablaMimic checkpoint")
    Mimic._check_distill_policy(policy,task)
    data = only(library.clips)
    size(data,1) == SM.state_dim(task) || throw(DimensionMismatch("motion state width mismatch"))
    feet = ankles(model)
    requested = size(data,2)-1
    denominator = 5f0 * task.dt * requested
    SM.reset!(env,data[:,1])
    initial = measurements(model,feet,SM.state(env),data[:,1])
    previous = zeros(Float32,task.joints,1)
    total, trace = 0f0, NamedTuple[]
    stop = nothing
    for step in 1:requested
        frame = step + 1
        refs = SM.motion_window(library.clips,(1,),(frame,),p.goal_frames,p.goal_stride)
        action = Mimic.policy_action(policy,task,reshape(SM.state(env),:,1),refs)
        target = vec(SM.processed_action(task,action))
        all(isfinite,target) || error("invalid action at step $step")
        after = try
            SM.step!(env,target)
        catch err
            err isa SM.UnstableSimulation || rethrow()
            # A discarded integration attempt has no state, reward or trace row.
            stop = (; reason=:unstable,step,frame,time_s=err.time)
            break
        end
        reward, done = SM.tracking_reward(task,reshape(after,:,1),data[:,frame:frame],action,previous)
        isfinite(only(reward)) && isfinite(only(done)) || error("invalid tracking score at step $step")
        previous = action
        total += only(reward)
        metrics = measurements(model,feet,after,data[:,frame])
        failed = only(done) >= 0.5f0
        time_s = SM.simulation_time(env)
        push!(trace,(; step,frame,time_s,metrics...,action_min=minimum(action),action_max=maximum(action),
            target_min_rad=minimum(target),target_max_rad=maximum(target),reward=only(reward),
            normalized_return=total/denominator,failed))
        if failed || step == requested
            reason = failed ? fall_reason(task,metrics) : :completed
            reason == :none && error("termination disagrees with height and orientation at step $step")
            stop = (; reason,step,frame,time_s)
            break
        end
    end
    evaluation = (; clip=1,start=1,steps=length(trace),requested,failed=stop.reason != :completed,
                   normalized_return=total/denominator)
    evaluation == Mimic.evaluate!(env,policy,library) || error("trace differs from Mimic.evaluate!")
    return (; evaluation, evaluation_matches=true, stop, initial, trace)
end

digest(file) = bytes2hex(open(sha256,file))

function main(args)
    args == ["--help"] && return print(HELP)
    (; xml,out,checkpoint,clip,engine,fps) = options(args)
    dt = inv(Float32(fps))
    model = NE.load_g1(xml;dt)
    env = if engine == "native"
        NE.Env(model)
    else
        skeleton = SM.load_skeleton(xml; tracked_body_names=SM.G1_TRACKED_BODIES)
        SM.MuJoCoEnv(xml;dt,skeleton)
    end
    try
        policy = Mimic.load_policy(checkpoint)
        library = SM.MotionLibrary([SM.load_motion(clip,env)])
        run = trace!(env,model,policy,library)
        report = (; engine,fps,substeps=env.task.decimation,method=policy.method,
            balance=policy.head isa Mimic.G1Balance, xml_sha256=digest(xml),
            checkpoint_sha256=digest(checkpoint), clip=basename(clip),clip_sha256=digest(clip),
            height_threshold_m=env.task.height_threshold, up_error_threshold=env.task.orientation_threshold,
            run...)
        mkpath(dirname(abspath(out)))
        open(out,"w") do io
            JSON3.pretty(io,report)
        end
        println(run.evaluation,"  stop=",run.stop.reason)
        return report
    finally
        close(env)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
