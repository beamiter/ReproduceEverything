#!/usr/bin/env julia
module NablaReferences

using MotionControl

const FPS = 60
const HELP = """
Usage: julia --project=motion motion/scripts/nabla_references.jl G1.xml OUT [--long-tests]

Write left.npz and right.npz for training and both.npz for validation to
a new directory. --long-tests adds three slower held-out motions. These
60 Hz references prescribe arm trajectories with the pelvis fixed in
space. Only the mjlab G1 XML is needed.
"""

function reference(env, steps, arms)
    n = env.task.joints
    clip = zeros(Float32, SuperMimic.state_dim(env.task), steps+1)
    clip[3,:] .= 0.758f0
    clip[4,:] .= 1
    clip[8:7+n,:] .= env.task.neutral_position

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

function main(args)
    args == ["--help"] && return print(HELP)
    paths = filter(!=("--long-tests"),args)
    length(paths) == 2 && length(args) <= 3 && !any(startswith("--"),paths) || error(HELP)
    xml, out = paths
    (ispath(out) || islink(out)) && error("choose a fresh output directory")
    env = NablaEngine.Env(NablaEngine.load_g1(xml;dt=inv(Float32(FPS))))
    mkpath(dirname(abspath(out)))
    mkdir(out)
    function write_clip(name,steps,arms)
        clip = reference(env,steps,arms)
        file = NablaEngine.save_motion(joinpath(out,name*".npz"),env,clip)
        SuperMimic.load_motion(file,env) == clip || error("round-trip mismatch for $name")
    end
    for (name,steps,slow,arms) in (("left",45,120,("left",)), ("right",105,150,("right",)),
                                   ("both",75,180,("left","right")))
        write_clip(name,steps,arms)
        "--long-tests" in args && write_clip(name*"_slow",slow,arms)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
