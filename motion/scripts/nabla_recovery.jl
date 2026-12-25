#!/usr/bin/env julia
module NablaRecovery

using MotionControl, LinearAlgebra, JSON3
include("nabla_ablation.jl")
const SM = SuperMimic
const Compare = NablaAblation.CompareNabla
const HELP = """
Usage: julia --project=motion motion/scripts/nabla_recovery.jl [--mujoco]
       G1.xml POLICY.jls OUT.json

Replay a trusted 60 Hz G1 NablaMimic policy with and without standing
feedback. Change only the initial horizontal velocity, then track a
constant neutral pose for six seconds. Add --mujoco to repeat on MuJoCo.
"""
const HZ = 60
const STEPS = 6HZ
const HOLD = HZ ÷ 2
const LIMITS = (speed_m_s=0.05, tilt_deg=5.0, height_error_m=0.05)
const TRIALS = [("none",0.0); [(axis,v) for axis in ("x","y") for v in (-0.5,-0.25,-0.1,0.1,0.25,0.5)]]

function options(args)
    paths = filter(!=("--mujoco"),args)
    length(paths) == 3 && length(args) <= 4 && !any(startswith("--"),paths) || error(HELP)
    xml,checkpoint,out = paths
    (ispath(out) || islink(out)) && error("choose a fresh output path")
    all(isfile,(xml,checkpoint)) || error("missing XML or checkpoint")
    return (; xml,checkpoint,out,mujoco="--mujoco" in args)
end

# Frame 1 sets the initial condition. The first goal is frame 2, so a
# horizontal velocity never enters the commanded reference window.
function trial(env,policy,pose,axis,speed)
    task = env.task
    clip = repeat(pose,1,STEPS+1)
    velocity = 8 + task.joints
    axis == "x" && (clip[velocity,1] = speed)
    axis == "y" && (clip[velocity+1,1] = speed)
    SM.reset!(env,clip[:,1])
    refs = repeat(reshape(pose,:,1,1),1,1,policy.base.goal_frames)
    previous = zeros(Float32,task.joints,1)
    total = 0f0
    failed = unstable = false
    n = last_violation = 0
    tail = zeros(3)
    drift = nothing
    for step in 1:STEPS
        action = Mimic.policy_action(policy,task,reshape(SM.state(env),:,1),refs)
        after = try
            reshape(SM.step!(env,vec(SM.processed_action(task,action))),:,1)
        catch err
            err isa SM.UnstableSimulation || rethrow()
            failed = unstable = true
            break
        end
        reward,done = SM.tracking_reward(task,after,refs[:,:,1],action,previous)
        previous = action
        total += only(reward)
        n = step
        speed_xy = hypot(Float64(after[velocity]),Float64(after[velocity+1]))
        q = normalize(Float64.(after[4:7]))
        tilt = 2asind(min(1.0,hypot(q[2],q[3])))
        height = abs(Float64(after[3])-pose[3])
        drift = hypot(Float64(after[1])-pose[1],Float64(after[2])-pose[2])
        all(isfinite,(speed_xy,tilt,height,drift,total,only(done))) || error("invalid simulation values")
        if !(speed_xy < LIMITS.speed_m_s && tilt < LIMITS.tilt_deg && height < LIMITS.height_error_m)
            last_violation = n
        end
        n > STEPS-HOLD && (tail .= max.(tail,(speed_xy,tilt,height)))
        failed = only(done) >= 0.5f0
        failed && break
    end
    completed = !failed && n == STEPS
    recovered = completed && n-last_violation >= HOLD
    normalized_return = total/(5f0 * task.dt * STEPS)
    check = Mimic.evaluate!(env,policy,SM.MotionLibrary([clip]))
    check.steps == n && check.failed == failed && check.normalized_return == normalized_return ||
        error("recovery trial differs from Mimic.evaluate!")
    return (; axis,speed_m_s=speed,steps=n,completed,unstable,recovered,normalized_return,
        settled_from_s=recovered ? (last_violation+1)/HZ : nothing,final_drift_m=drift,
        tail_peak=completed ? NamedTuple{keys(LIMITS)}(Tuple(tail)) : nothing)
end

function replay(env,policies,pose)
    return map((:plain,:balanced)) do condition
        policy = getproperty(policies,condition)
        trials = [trial(env,policy,pose,a,v) for (a,v) in TRIALS]
        (; condition, completed=count(r->r.completed,trials), recovered=count(r->r.recovered,trials), trials)
    end
end

function main(args)
    args == ["--help"] && return print(HELP)
    (; xml,checkpoint,out,mujoco) = options(args)
    model = NablaEngine.load_g1(xml;dt=1f0/HZ)
    native = NablaEngine.Env(model)
    policies = NablaAblation.variants(Mimic.load_policy(checkpoint),native)
    pose = SM.state(native)
    pose[1:7] .= (0,0,0.758,1,0,0,0)
    pose[8+model.task.joints:end] .= 0
    results = (; native=replay(native,policies,pose))
    if mujoco
        skeleton = SM.load_skeleton(xml;tracked_body_names=SM.G1_TRACKED_BODIES)
        other = SM.MuJoCoEnv(xml;dt=model.task.dt,skeleton)
        try
            Compare.check_engines(native,other,SM.MotionLibrary([repeat(pose,1,2)]))
            results = (; results...,mujoco=replay(other,policies,pose))
        finally
            close(other)
        end
    end
    protocol = (; hz=HZ,steps=STEPS,hold_steps=HOLD,limits=LIMITS,initial_height_m=pose[3],
        input="Initial world root velocity only. All goals are at rest.",
        recovery="Complete and stay strictly below all limits for the final hold. No XY position requirement.")
    report = (; xml_sha256=Compare.digest(xml),checkpoint_sha256=Compare.digest(checkpoint),
        protocol,evaluation_matches=true,results...)
    mkpath(dirname(abspath(out)))
    open(out,"w") do io
        JSON3.pretty(io,report)
        println(io)
    end
    for (engine,groups) in pairs(results), g in groups
        println(engine," ",g.condition," recovered=",g.recovered,"/",length(g.trials))
    end
    return report
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
