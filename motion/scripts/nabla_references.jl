#!/usr/bin/env julia
module NablaReferences

using MotionControl

const FPS = 60
const HELP = """
Usage: julia --project=motion motion/scripts/nabla_references.jl G1.xml OUT [--long-tests] [--sustained] [--endurance]

Write left.npz and right.npz for training and both.npz for validation to
a new directory. --long-tests adds three slower held-out motions.
--sustained adds four six-second tests named stand, alternating, repeated
and staggered. --endurance adds relay and wave (eight seconds each) and
offset (twelve seconds). These 60 Hz references prescribe arm trajectories
with the pelvis fixed in space. Only the mjlab G1 XML is needed.
"""

# Each entry gives the arm, zero-based start step and duration in steps.
const SUSTAINED = (
    stand=(),
    alternating=[(isodd(i) ? "right" : "left",90*i,90) for i in 0:3],
    repeated=[(side,120*i,120) for i in 0:2 for side in ("left","right")],
    staggered=[("left",0,180),("left",180,180),("right",45,120),("right",195,120)])

const ENDURANCE = (
    relay=(steps=8*FPS, pulses=[(iseven(i) ? "right" : "left",80*i,80) for i in 0:5]),
    wave=(steps=8*FPS, pulses=[(side,start,duration)
        for (start,duration) in ((0,90),(90,150),(240,150),(390,90)) for side in ("left","right")]),
    offset=(steps=12*FPS, pulses=[(side,180*i+lag,150)
        for i in 0:3 for (side,lag) in (("left",0),("right",30))]))

function reference(env, steps, arms)
    n = env.task.joints
    clip = zeros(Float32, SuperMimic.state_dim(env.task), steps+1)
    clip[3,:] .= 0.758f0
    clip[4,:] .= 1
    clip[8:7+n,:] .= env.task.neutral_position
    isempty(arms) || reach!(clip,env,arms)
    return clip
end

function reach!(clip, env, arms)
    n, steps = env.task.joints, size(clip,2)-1
    # Match mimic_references.py's inclusive linspace and analytic velocities.
    # Compute moving joints in Float64 before rounding the final samples.
    phase = [i * (2pi / steps) for i in 0:steps]
    phase[end] = 2pi
    reach = (1 .- cos.(phase)) ./ 2
    sine = sin.(phase)
    for side in arms, (part,base,amplitude) in (("shoulder_pitch",0.2,-0.62), ("elbow",0.6,-0.35))
        j = only(findall(==("$(side)_$(part)_joint"),env.joint_names))
        clip[7+j,:] .= base .+ amplitude .* reach
        clip[13+n+j,:] .= (amplitude * (pi * FPS / steps)) .* sine
    end
    return clip
end

function sustained_reference(env, pulses; steps=6*FPS)
    clip = reference(env,steps,())
    for (side,start,duration) in pulses
        # Neighbouring reaches share a neutral endpoint. Only write the
        # moving arm so independent left and right phases can overlap.
        reach!(view(clip,:,start+1:start+1+duration),env,(side,))
    end
    return clip
end

function options(args)
    flags = filter(startswith("--"),args)
    paths = filter(!startswith("--"),args)
    length(paths) == 2 && allunique(flags) &&
        all(f -> f in ("--long-tests","--sustained","--endurance"),flags) || error(HELP)
    return (paths[1],paths[2],"--long-tests" in flags,"--sustained" in flags,"--endurance" in flags)
end

function main(args)
    args == ["--help"] && return print(HELP)
    xml, out, slow_tests, sustained, endurance = options(args)
    (ispath(out) || islink(out)) && error("choose a fresh output directory")
    env = NablaEngine.Env(NablaEngine.load_g1(xml;dt=inv(Float32(FPS))))
    mkpath(dirname(abspath(out)))
    mkdir(out)
    function write_clip(name,clip)
        file = NablaEngine.save_motion(joinpath(out,string(name,".npz")),env,clip)
        SuperMimic.load_motion(file,env) == clip || error("round-trip mismatch for $name")
    end
    for (name,steps,slow,arms) in (("left",45,120,("left",)), ("right",105,150,("right",)),
                                   ("both",75,180,("left","right")))
        write_clip(name,reference(env,steps,arms))
        slow_tests && write_clip(name*"_slow",reference(env,slow,arms))
    end
    if sustained
        for (name,pulses) in pairs(SUSTAINED)
            write_clip(name,sustained_reference(env,pulses))
        end
    end
    if endurance
        for (name,spec) in pairs(ENDURANCE)
            write_clip(name,sustained_reference(env,spec.pulses; steps=spec.steps))
        end
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
