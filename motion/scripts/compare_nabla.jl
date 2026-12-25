#!/usr/bin/env julia
module CompareNabla

using MotionControl, JSON3, SHA
const SM = SuperMimic
const HELP = """
Usage: julia --project=motion motion/scripts/compare_nabla.jl [--fps HZ] [--model-order]
       G1.xml OUT.json MUJOCO_POLICY.jls NATIVE_POLICY.jls CLIP.npz [CLIP.npz ...]

Replay two trusted NablaMimic checkpoints, each on both Julia and MuJoCo.
The checkpoint order identifies the training engines. Set MUJOCO_LIBRARY
and use PYTHON for MuJoCo skeleton import. Supply the full G1 asset directory for MuJoCo.
Default control rate is 60 Hz. Use --model-order for unnamed NPZ joints
only when they already follow the XML joint order. Choose a new output file.

Both engines start at frame 1 and use their own simulated observations.
Each clip has equal weight. Early failures forfeit all remaining rewards.
transfer_delta is the other engine's mean return minus the training engine's
mean return. Each policy is reloaded and all scores must repeat exactly.
"""

digest(path) = bytes2hex(open(sha256, path))

function options(args)
    paths = String[]
    fps = nothing
    model_order = false
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--fps"
            isnothing(fps) && i < length(args) || error("supply --fps once with a positive integer")
            i += 1
            fps = parse(Int, args[i])
            fps > 0 || error("--fps must be positive")
        elseif arg == "--model-order"
            model_order && error("duplicate --model-order")
            model_order = true
        elseif startswith(arg, "--")
            error("unknown option $arg")
        else
            push!(paths,arg)
        end
        i += 1
    end
    length(paths) >= 5 || error(HELP)
    xml, out = paths[1:2]
    policies, clips = paths[3:4], paths[5:end]
    (ispath(out) || islink(out)) && error("choose a fresh output path")
    all(isfile, [xml; policies; clips]) || error("missing XML, checkpoint or motion file")
    allunique(digest.(clips)) || error("duplicate reference clips")
    return (; xml, out, policies, clips, fps=something(fps,60), model_order)
end

function check_engines(native, mujoco, library)
    native.joint_names == mujoco.joint_names || error("engine joint order mismatch")
    for key in (:joints, :dt, :decimation, :joint_lower, :joint_upper, :neutral_position,
                :action_scale, :height_threshold, :orientation_threshold, :termination_softness)
        getproperty(native.task,key) == getproperty(mujoco.task,key) || error("task mismatch in $key")
    end
    for key in (:parents, :joint_bodies, :tracked_bodies)
        getproperty(native.task.skeleton,key) == getproperty(mujoco.task.skeleton,key) ||
            error("skeleton mismatch in $key")
    end
    for clip in library.clips
        x = SM.reset!(native,clip[:,1])
        y = SM.reset!(mujoco,clip[:,1])
        isapprox(x,y;atol=1f-6,rtol=1f-6) || error("engine reset states differ")
    end
end

function replay(path, training_engine, native, mujoco, library)
    policy = Mimic.load_policy(path)
    Mimic.XLA.canonical(policy.method) == :nablamimic || error("expected a NablaMimic checkpoint")
    Mimic._check_distill_policy(policy,native.task)
    evaluate(p) = (; mujoco=Mimic.evaluate_library!(mujoco,p,library),
                     native=Mimic.evaluate_library!(native,p,library))
    scores = evaluate(policy)
    scores == evaluate(Mimic.load_policy(path)) || error("non-repeatable checkpoint replay")
    for (i,clip) in pairs(library.clips), score in scores
        e = score.evaluations[i]
        e.start == 1 && e.requested == size(clip,2)-1 && 0 <= e.steps <= e.requested &&
            (e.failed || e.steps == e.requested) || error("unexpected evaluation horizon")
    end
    delta = scores.native.mean_return - scores.mujoco.mean_return
    transfer_delta = training_engine == :mujoco ? delta : -delta
    report = (; training_engine, sha256=digest(path), scores..., transfer_delta, reload_matches=true)
    return policy.head isa Mimic.G1Balance ? (; report...,controller="g1_balance") : report
end

function main(args)
    args == ["--help"] && return print(HELP)
    (; xml, out, policies, clips, fps, model_order) = options(args)
    dt = inv(Float32(fps))
    native = NablaEngine.Env(NablaEngine.load_g1(xml;dt))
    skeleton = SM.load_skeleton(xml;tracked_body_names=SM.G1_TRACKED_BODIES)
    mujoco = SM.MuJoCoEnv(xml;dt,skeleton)
    try
        joint_order = model_order ? native.joint_names : nothing
        library = SM.MotionLibrary([SM.load_motion(file,native;joint_order) for file in clips])
        check_engines(native,mujoco,library)
        results = [replay(path,engine,native,mujoco,library)
                   for (path,engine) in zip(policies,(:mujoco,:native))]
        report = (; fps, substeps=native.task.decimation, model_order, xml_sha256=digest(xml),
                  clips=[(;name=basename(f),sha256=digest(f)) for f in clips], policies=results)
        mkpath(dirname(abspath(out)))
        open(out,"w") do io
            JSON3.pretty(io,report)
        end
        for p in results
            println("training_engine=",p.training_engine,"  mujoco=",p.mujoco.mean_return,
                    "  native=",p.native.mean_return,"  transfer_delta=",p.transfer_delta)
        end
        return report
    finally
        close(mujoco)
        close(native)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
