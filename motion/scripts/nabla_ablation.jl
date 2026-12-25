#!/usr/bin/env julia
module NablaAblation

using MotionControl, JSON3, SHA
include("compare_nabla.jl")
const SM = SuperMimic
const HELP = """
Usage: julia --project=motion motion/scripts/nabla_ablation.jl [--mujoco]
       G1.xml POLICY.jls OUTDIR CLIP.npz [CLIP.npz ...]

Replay four combinations of the same reference, G1 standing controller and
learned residual. Requires named 60 Hz motions and a trusted NablaMimic policy
trained with that XML and rate. Older policies do not store the joint names.
Write plain.jls and balanced.jls with identical neural parameters, plus
report.json, to a fresh directory. Add --mujoco for a second replay engine.
"""

function options(args)
    files = filter(!=("--mujoco"),args)
    length(files) >= 4 && length(files)+1 >= length(args) &&
        !any(startswith("--"),files) || error(HELP)
    xml, checkpoint, out = files[1:3]
    clips = files[4:end]
    (ispath(out) || islink(out)) && error("choose a fresh output directory")
    all(isfile,[xml,checkpoint,clips...]) || error("missing XML, checkpoint or clip")
    allunique(CompareNabla.digest.(clips)) || error("duplicate reference clips")
    return (; xml, checkpoint, out, clips, mujoco="--mujoco" in args)
end

# The decoder's last layer is affine. Zero its output in a private copy so
# both reference controllers still use the policy's action limits and scale.
function no_residual(policy)
    copy = deepcopy(policy)
    layer = last(values(copy.base.parameters.decoder))
    fill!(layer.weight,0)
    fill!(layer.bias,0)
    return copy
end

function variants(policy,env)
    plain = Mimic.with_balance(policy,env.task,env.joint_names;enabled=false)
    balanced = policy.head isa Mimic.G1Balance ? deepcopy(policy) :
        Mimic.with_balance(policy,env.task,env.joint_names)
    n = env.task.joints
    expected = Mimic.G1Balance(env.task,env.joint_names)
    balanced.head.feedforward[:,n+1:2n] == expected.feedforward[:,n+1:2n] ||
        error("controller velocity lead is incompatible with the 60 Hz model")
    return (; reference=no_residual(plain),plain,controller=no_residual(balanced),balanced)
end

function replay(env,library,policies)
    scores = map(p -> Mimic.evaluate_library!(env,p,library),policies)
    return (; scores..., controller_delta=scores.balanced.mean_return-scores.plain.mean_return,
        residual_delta=scores.balanced.mean_return-scores.controller.mean_return)
end

function save_outputs(out, policies, native, library, scores, metadata)
    parent = dirname(abspath(out))
    mkpath(parent)
    mktempdir(parent) do tmp
        folder = mkdir(joinpath(tmp,"ablation"))
        function save(name)
            p = getproperty(policies,name)
            path = Mimic.save_policy(joinpath(folder,string(name)*".jls"),p)
            loaded = Mimic.load_policy(path)
            typeof(loaded.head) === typeof(p.head) &&
                Mimic.evaluate_library!(native,loaded,library) == getproperty(scores.native,name) ||
                error("checkpoint reload changed native replay")
            return CompareNabla.digest(path)
        end
        report = (; metadata..., plain_sha256=save(:plain),balanced_sha256=save(:balanced),
            native_reload_matches=true,scores...)
        open(joinpath(folder,"report.json"),"w") do io
            JSON3.pretty(io,report)
            println(io)
        end
        mv(folder,out)
        return report
    end
end

function main(args)
    args == ["--help"] && return print(HELP)
    (;xml,checkpoint,out,clips,mujoco) = options(args)
    model = NablaEngine.load_g1(xml;dt=1f0/60)
    native = NablaEngine.Env(model)
    policy = Mimic.load_policy(checkpoint)
    policies = variants(policy,native)
    library = SM.MotionLibrary([SM.load_motion(f,native) for f in clips])
    allunique(library.clips) || error("duplicate decoded reference clips")
    scores = (;native=replay(native,library,policies))
    if mujoco
        skeleton = SM.load_skeleton(xml;tracked_body_names=SM.G1_TRACKED_BODIES)
        other = SM.MuJoCoEnv(xml;dt=model.task.dt,skeleton)
        try
            CompareNabla.check_engines(native,other,library)
            scores = (;scores...,mujoco=replay(other,library,policies))
        finally
            close(other)
        end
    end
    metadata = (; fps=60,xml_sha256=CompareNabla.digest(xml),
        checkpoint_sha256=CompareNabla.digest(checkpoint),
        input_balance=policy.head isa Mimic.G1Balance,
        clips=[(;name=basename(f),sha256=CompareNabla.digest(f)) for f in clips])
    report = save_outputs(out,policies,native,library,scores,metadata)
    for (name,s) in pairs(scores)
        println(name,"  plain=",s.plain.mean_return,"  balanced=",s.balanced.mean_return,
            "  completed=",s.balanced.completed,"/",length(clips))
    end
    return report
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
