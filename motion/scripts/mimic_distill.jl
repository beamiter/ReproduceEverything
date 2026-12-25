#!/usr/bin/env julia
module MimicDistillation

using MotionControl, Random, JSON3
import Lux
const SM = SuperMimic
const M = Mimic

function fit(task, library, teachers, epochs, out; states=library.clips, filename="policy.jls")
    cfg = SM.TrainingConfig(actor_hidden=(16,16), latent_dim=4, goal_frames=3,
        goal_stride=2, learning_rate=0.003f0)
    result = M.distill_policy(task,library,teachers; states,config=cfg,epochs,
        batch_size=64,rng=MersenneTwister(213))
    mkpath(out)
    student = M.load_policy(M.save_policy(joinpath(out,filename),result.policy))
    M.distillation_error(student,task,library,teachers; states) == result.after ||
        error("policy reload changed joint target errors")
    summary = (; epochs, seed=213, result.before, result.after, result.losses,
        teacher_methods=string.([p.method for p in teachers]),
        teacher_parameters=[Lux.parameterlength(p.base.parameters) for p in teachers],
        student_parameters=Lux.parameterlength(student.base.parameters), reload_matches=true)
    return student, summary
end

# Separate phases and frequencies for the held-out motions. Recorded states
# deliberately lag the reference in the first joint.
function wave(task, style, n, phase, frequency)
    t = phase .+ frequency * task.dt .* (0:n-1)
    x = zeros(Float32,SM.state_dim(task),n)
    x[3:4,:] .= 1
    x[8,:] .= 0.22f0 .* sin.(t) .+ 0.25f0 * style
    x[9,:] .= 0.17f0 .* cos.(t) .- 0.2f0 * style
    x[16,:] .= 0.22f0 * frequency .* cos.(t)
    x[17,:] .= -0.17f0 * frequency .* sin.(t)
    observed = copy(x)
    observed[8,:] .-= 0.06f0 .* x[16,:]
    return x, observed
end

function example(out)
    task = SM.GenCoordTask(2;action_scale=[0.25f0,0.3f0])
    train = [wave(task,i, i < 0 ? 161 : 97,0f0,4.1f0) for i in (-1,1)]
    test = [wave(task,i,85,0.71f0,3.8f0) for i in (-1,1)]
    library = SM.MotionLibrary(first.(train))
    validation = SM.MotionLibrary(first.(test))
    # Frozen seeded actors, not trained robot controllers. Both use the
    # same residual action convention but have different lookahead.
    teachers = map(1:2) do i
        cfg = SM.TrainingConfig(actor_hidden=(24,24),latent_dim=8,goal_frames=i+1,
            goal_stride=i,wm_hidden=(8,),critic_hidden=(8,),replay_capacity=16)
        p = SM.Trainer(task,library; config=cfg,rng=MersenneTwister(500+i)).policy
        M.Policy(p,M.Residual(task.neutral_position,task.action_scale),(:instanttrack,:xmimic)[i])
    end
    student, report = fit(task,library,teachers,100,out; states=last.(train))
    baseline = deepcopy(student)
    layer = last(values(baseline.base.parameters.decoder))
    fill!(layer.weight,0)
    fill!(layer.bias,0)
    score(p) = M.distillation_error(p,task,validation,teachers; states=last.(test))
    reference_only, held_out = score(baseline), score(student)
    @assert report.student_parameters < minimum(report.teacher_parameters)
    @assert report.after.rmse < report.before.rmse
    @assert all(held_out.per_clip .< reference_only.per_clip)
    return (; mode="synthetic",report...,reference_only,held_out)
end

function from_files(xml, fps, epochs, out, pairs, model_order, rounds, dagger_epochs)
    fps > 0 && epochs > 0 || error("fps and epochs must be positive")
    skeleton = SM.load_skeleton(xml;tracked_body_names=SM.G1_TRACKED_BODIES)
    env = SM.MuJoCoEnv(xml;dt=inv(Float32(fps)),skeleton)
    try
        joint_order = model_order ? env.joint_names : nothing
        teachers = M.load_policy.(pairs[1:2:end])
        files = pairs[2:2:end]
        library = SM.MotionLibrary([SM.load_motion(f,env; joint_order) for f in files])
        student, report = fit(env.task,library,teachers,epochs,out;
                              filename=rounds > 0 ? "offline.jls" : "policy.jls")
        if rounds > 0
            seed, batch_size, learning_rate = 214, 64, 3f-4
            result = M.dagger_policy(env,student,library,teachers; rounds,epochs=dagger_epochs,
                batch_size,learning_rate,rng=MersenneTwister(seed))
            loaded = M.load_policy(M.save_policy(joinpath(out,"policy.jls"),result.policy))
            M.distillation_error(loaded,env.task,library,teachers) == result.after ||
                error("DAgger reload changed joint target errors")
            comparisons = map(eachindex(files)) do i
                evaluate(p) = M.evaluate!(env,p,library;clip=i)
                final = evaluate(loaded)
                final == evaluate(result.policy) || error("DAgger reload changed closed-loop tracking")
                (; motion=basename(files[i]),teacher=evaluate(teachers[i]),offline=evaluate(student),student=final)
            end
            return (; mode="dagger",fps,offline=report,rounds,epochs=dagger_epochs,seed,batch_size,
                     learning_rate,result.before,result.after,result.history,comparisons,reload_matches=true)
        end
        comparisons = map(eachindex(files)) do i
            evaluate(p) = M.evaluate!(env,p,library;clip=i)
            (; motion=basename(files[i]), teacher=evaluate(teachers[i]), student=evaluate(student))
        end
        return (; mode="reference",fps,report...,comparisons)
    finally
        close(env)
    end
end

function main(args)
    if isempty(args)
        return mktempdir() do dir
            main([joinpath(dir,"demo")])
        end
    end
    model_order = "--model-order" in args
    argv = filter(!=("--model-order"),args)
    function positive_option(flag,default)
        indices = findall(==(flag),argv)
        isempty(indices) && return default
        i = only(indices)
        i < length(argv) || error("missing value for $flag")
        value = parse(Int,argv[i+1])
        value > 0 || error("$flag requires a positive integer")
        deleteat!(argv,i:i+1)
        return value
    end
    rounds = positive_option("--dagger-rounds",0)
    "--dagger-epochs" in argv && rounds == 0 && error("--dagger-epochs requires --dagger-rounds")
    dagger_epochs = positive_option("--dagger-epochs",5)
    demo = !model_order && rounds == 0 && length(argv) == 1
    demo || (length(argv) >= 6 && iseven(length(argv))) ||
        error("usage: mimic_distill.jl [OUTDIR] or [--model-order] [--dagger-rounds N [--dagger-epochs E]] XML FPS EPOCHS OUTDIR TEACHER.jls CLIP.npz ...")
    out = demo ? only(argv) : argv[4]
    (ispath(out) || islink(out)) && error("choose a fresh output directory")
    report = demo ? example(out) : from_files(argv[1],parse(Int,argv[2]),parse(Int,argv[3]),
                                             out,argv[5:end],model_order,rounds,dagger_epochs)
    open(joinpath(out,"report.json"),"w") do io
        JSON3.pretty(io,report)
    end
    JSON3.pretty(stdout,report)
    println()
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
