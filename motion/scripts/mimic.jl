#!/usr/bin/env julia
using MotionControl, Random, JSON3

const SM = SuperMimic
const methods_by_name = Dict("instanttrack"=>Mimic.InstantTrack, "blinkmimic"=>Mimic.BlinkMimic,
                             "xmimic"=>Mimic.XMimic, "nablamimic"=>Mimic.NablaMimic)

function tracking_options(args)
    every = nothing
    validation = String[]
    argv = String[]
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in ("--select-every", "--validation")
            i += 1
            i <= length(args) && !startswith(args[i], "--") || error("missing value for $arg")
            if arg == "--select-every"
                isnothing(every) || error("duplicate --select-every")
                every = parse(Int, args[i])
                every > 0 || error("--select-every must be positive")
            else
                push!(validation, args[i])
            end
        elseif !(arg in ("--smoke", "--pilot", "--model-order", "--balance-clips"))
            startswith(arg, "--") && error("unknown flag $arg")
            push!(argv, arg)
        end
        i += 1
    end
    !isempty(validation) && isnothing(every) && error("--validation requires --select-every")
    return (; argv, every, validation, balance_clips="--balance-clips" in args)
end

function main(args)
    smoke = "--smoke" in args
    pilot = "--pilot" in args
    smoke && pilot && error("select only one training size")
    model_order = "--model-order" in args
    (; argv, every, validation, balance_clips) = tracking_options(args)
    length(argv) >= 6 || error("usage: mimic.jl [--smoke | --pilot] [--model-order] [--balance-clips] [--select-every N [--validation FILE]...] METHOD XML FPS ITERATIONS OUTDIR CLIP.npz ...")
    name, xml, fps, rounds, out = argv[1:5]
    name = string(Mimic.XLA.canonical(Symbol(name)))
    count, hz = parse(Int, rounds), parse(Int, fps)
    count > 0 && hz > 0 || error("iterations and fps must be positive")
    haskey(methods_by_name, name) || error("unknown tracking method $name")
    ispath(out) && error("choose a fresh output directory")
    if !isempty(validation)
        train_files = realpath.(argv[6:end])
        valid_files = realpath.(validation)
        allunique(valid_files) && isdisjoint(train_files, valid_files) ||
            error("use separate, distinct --validation files")
    end
    make = methods_by_name[name]
    recipe = smoke ? make(; balance_clips, probe_start=2, deadline=1, ramp=2, probe_every=10) :
        pilot ? make(; balance_clips, probe_start=100, deadline=200, ramp=100, probe_every=25) :
        make(; balance_clips)
    direct = name == "nablamimic"
    config = smoke ? SM.TrainingConfig(wm_hidden=(24,24), actor_hidden=(24,24), critic_hidden=(16,),
        learning_rate=4f-4, latent_dim=8, goal_frames=3, goal_stride=2, wm_steps=2, horizon=3,
        wm_batch=8, actor_batch=4, wm_updates=1, critic_epochs=1, critic_minibatches=1,
        replay_capacity=2048) : pilot ? SM.TrainingConfig(wm_hidden=(96,96,96),
        actor_hidden=(96,64,32), critic_hidden=(64,32), learning_rate=4f-4, latent_dim=16,
        goal_frames=5, goal_stride=3, wm_steps=4, horizon=10, wm_batch=32,
        actor_batch=direct ? 4 : 24, wm_updates=3, critic_epochs=2, critic_minibatches=2,
        replay_capacity=8192) : SM.TrainingConfig(learning_rate=4f-4,
            actor_batch=direct ? 4 : 64, horizon=direct ? 64 : 32)
    skeleton = SM.load_skeleton(xml; tracked_body_names=SM.G1_TRACKED_BODIES)
    envs = SM.MuJoCoEnv[]
    try
        for i in 1:(direct ? 2+config.actor_batch : 3)
            push!(envs, SM.MuJoCoEnv(xml; dt=inv(Float32(hz)), skeleton))
        end
        env, probe = first(envs), last(envs)
        joint_order = model_order ? env.joint_names : nothing
        lib = SM.MotionLibrary([SM.load_motion(f, env; joint_order) for f in argv[6:end]])
        selection_lib = isempty(validation) ? lib :
            SM.MotionLibrary([SM.load_motion(f, env; joint_order) for f in validation])
        feet = [only(findall(==(side * "_ankle_roll_link"), SM.G1_TRACKED_BODIES)) for side in ("left","right")]
        tracker = Mimic.Tracker(recipe, envs[1:2], lib; config, feet, joint_names=env.joint_names)
        mkpath(out)
        warmup = Mimic.collect!(tracker, smoke ? 24 : 64)
        evaluate(p, steps) = [Mimic.evaluate!(probe, p, lib; clip=i, steps)
            for i in eachindex(lib.clips)]
        before = evaluate(Mimic.deploy(tracker),typemax(Int))
        candidates = NamedTuple[]
        best = 0
        best_path = joinpath(out, "best.jls")
        function consider(iteration)
            snapshot = Mimic.deploy(tracker)
            score = Mimic.evaluate_library!(probe, snapshot, selection_lib)
            push!(candidates, (; iteration, score...))
            if best == 0 || Mimic._prefer_candidate(score, candidates[best])
                best = length(candidates)
                Mimic.save_policy(best_path, snapshot)
            end
        end
        isnothing(every) || consider(0)
        history = []
        for i in 1:count
            result = direct ? Mimic.nabla_iteration!(tracker, envs[3:end]) :
                Mimic.train_iteration!(tracker; collect_steps=smoke ? 8 : 16, probe_env=probe)
            push!(history, result)
            if !isnothing(every) && (i % every == 0 || i == count)
                consider(i)
            end
            println("iteration=$i ", result)
            flush(stdout)
        end
        updates = direct ? tracker.iteration : tracker.actor_opt.step
        updates > 0 || error("no valid training windows")
        policy = Mimic.deploy(tracker)
        path = Mimic.save_policy(joinpath(out, "policy.jls"), policy)
        loaded = Mimic.load_policy(path)
        evaluations = evaluate(loaded,typemax(Int))
        evaluations == evaluate(policy,typemax(Int)) || error("policy reload changed deterministic evaluation")
        prefix = evaluate(loaded,25)
        selection = if !isnothing(every)
            saved = Mimic.load_policy(best_path)
            check = Mimic.evaluate_library!(probe, saved, selection_lib)
            check.evaluations == candidates[best].evaluations ||
                error("best checkpoint reload changed deterministic evaluation")
            (; every, source=isempty(validation) ? "training" : "validation",
               clips=basename.(isempty(validation) ? argv[6:end] : validation),
               candidates, best_iteration=candidates[best].iteration, reload_matches=true)
        end
        report = (; name, smoke, pilot, fps=hz, threads=Threads.nthreads(), balance_clips, selection,
            warmup, history, before, prefix, evaluations,
            tracker.decay_at, updates, world_updates=tracker.world_opt.step,
            reload_matches=true)
        open(joinpath(out, "report.json"), "w") do io
            JSON3.pretty(io, report)
        end
        println(evaluations)
    finally
        foreach(close, envs)
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
