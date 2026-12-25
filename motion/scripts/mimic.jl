#!/usr/bin/env julia
using MotionControl, Random, JSON3

const SM = SuperMimic
const methods_by_name = Dict("instanttrack"=>Mimic.InstantTrack, "blinkmimic"=>Mimic.BlinkMimic,
                             "xmimic"=>Mimic.XMimic, "nablamimic"=>Mimic.NablaMimic)

function tracking_options(args)
    engine = objective = target_rms = exploration = seed = nothing
    every = save_every = policy_ema = rank = nothing
    adapt_every = nothing
    uniform_share = nothing
    validation = String[]
    argv = String[]
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in ("--engine", "--actor-objective", "--target-rms", "--exploration", "--seed",
                   "--select-every", "--select-rank", "--validation", "--adapt-every", "--uniform-share",
                   "--policy-ema", "--save-every")
            i += 1
            i <= length(args) && !startswith(args[i], "--") || error("missing value for $arg")
            if arg == "--engine"
                isnothing(engine) || error("duplicate --engine")
                engine = args[i]
                engine in ("mujoco","native") || error("--engine expects mujoco or native")
            elseif arg == "--actor-objective"
                isnothing(objective) || error("duplicate --actor-objective")
                args[i] in ("window","bootstrap") || error("--actor-objective expects window or bootstrap")
                objective = Symbol(args[i])
            elseif arg == "--target-rms"
                isnothing(target_rms) || error("duplicate --target-rms")
                target_rms = parse(Float32,args[i])
                isfinite(target_rms) && target_rms > 0 || error("expected a positive target RMS in radians")
            elseif arg == "--exploration"
                isnothing(exploration) || error("duplicate --exploration")
                exploration = parse(Float32,args[i])
                isfinite(exploration) && exploration >= 0 || error("expected a nonnegative exploration scale")
            elseif arg == "--seed"
                isnothing(seed) || error("duplicate --seed")
                seed = parse(Int,args[i])
                seed >= 0 || error("seed must be nonnegative")
            elseif arg == "--policy-ema"
                isnothing(policy_ema) || error("duplicate --policy-ema")
                policy_ema = parse(Float32,args[i])
                0 <= policy_ema < 1 || error("--policy-ema must be in [0, 1)")
            elseif arg == "--save-every"
                isnothing(save_every) || error("duplicate --save-every")
                save_every = parse(Int,args[i])
                save_every > 0 || error("--save-every must be positive")
            elseif arg == "--select-every"
                isnothing(every) || error("duplicate --select-every")
                every = parse(Int, args[i])
                every > 0 || error("--select-every must be positive")
            elseif arg == "--select-rank"
                isnothing(rank) || error("duplicate --select-rank")
                args[i] in ("mean","worst") || error("--select-rank expects mean or worst")
                rank = Symbol(args[i])
            elseif arg == "--adapt-every"
                isnothing(adapt_every) || error("duplicate --adapt-every")
                adapt_every = parse(Int, args[i])
                adapt_every > 0 || error("--adapt-every must be positive")
            elseif arg == "--uniform-share"
                isnothing(uniform_share) || error("duplicate --uniform-share")
                uniform_share = parse(Float64, args[i])
                0 < uniform_share <= 1 || error("--uniform-share must be in (0, 1]")
            else
                push!(validation, args[i])
            end
        elseif !(arg in ("--smoke", "--pilot", "--model-order", "--balance-clips", "--g1-balance"))
            startswith(arg, "--") && error("unknown flag $arg")
            push!(argv, arg)
        end
        i += 1
    end
    !isnothing(rank) && isnothing(every) && error("--select-rank requires --select-every")
    !isempty(validation) && isnothing(every) && error("--validation requires --select-every")
    !isnothing(uniform_share) && isnothing(adapt_every) && error("--uniform-share requires --adapt-every")
    balance_clips = "--balance-clips" in args || !isnothing(adapt_every)
    return (; argv, engine=something(engine,"mujoco"), balance="--g1-balance" in args,
            every, rank=something(rank,:mean), validation, balance_clips, adapt_every, objective, target_rms, exploration, seed, policy_ema, save_every,
            uniform_share=something(uniform_share,0.2))
end

function main(args)
    smoke = "--smoke" in args
    pilot = "--pilot" in args
    smoke && pilot && error("select only one training size")
    model_order = "--model-order" in args
    (; argv, engine, balance, every, rank, validation, balance_clips, adapt_every, uniform_share,
       objective, target_rms, exploration, seed, policy_ema, save_every) = tracking_options(args)
    length(argv) >= 6 || error("usage: mimic.jl [--engine mujoco|native] [--g1-balance] [--actor-objective window|bootstrap] [--target-rms RAD] [--exploration STD] [--seed N] [--policy-ema D] [--save-every N] [--smoke | --pilot] [--model-order] [--balance-clips] [--adapt-every N [--uniform-share P]] [--select-every N [--select-rank mean|worst] [--validation FILE]...] METHOD XML FPS ITERATIONS OUTDIR CLIP.npz ...")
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
    direct = name == "nablamimic"
    native = engine == "native"
    native && !direct && error("--engine native requires nablamimic")
    balance && !direct && error("--g1-balance requires nablamimic")
    !direct && any(!isnothing,(objective,target_rms,exploration,seed,policy_ema,save_every)) &&
        error("actor objective, target RMS, exploration, seed, policy EMA and save interval require nablamimic")
    schedule = smoke ? (; probe_start=2, deadline=1, ramp=2, probe_every=10) :
        pilot ? (; probe_start=100, deadline=200, ramp=100, probe_every=25) : (;)
    recipe = isnothing(policy_ema) ? make(; balance_clips, schedule...) :
        make(; balance_clips, schedule..., decay=policy_ema)
    paired = direct && recipe.decay > 0
    defaults = Mimic.nabla_defaults(balance)
    objective = something(objective,defaults.objective)
    delta = something(target_rms,defaults.target_rms)
    exploration = something(exploration,0.1f0)
    seed = something(seed,1)
    config = smoke ? SM.TrainingConfig(; exploration, wm_hidden=(24,24), actor_hidden=(24,24), critic_hidden=(16,),
        learning_rate=4f-4, latent_dim=8, goal_frames=3, goal_stride=2, wm_steps=2, horizon=3,
        wm_batch=8, actor_batch=4, wm_updates=1, critic_epochs=1, critic_minibatches=1,
        replay_capacity=2048) : pilot ? SM.TrainingConfig(; exploration, wm_hidden=(96,96,96),
        actor_hidden=(96,64,32), critic_hidden=(64,32), learning_rate=4f-4, latent_dim=16,
        goal_frames=5, goal_stride=3, wm_steps=4, horizon=10, wm_batch=32,
        actor_batch=direct ? 4 : 24, wm_updates=3, critic_epochs=2, critic_minibatches=2,
        replay_capacity=8192) : SM.TrainingConfig(; exploration, learning_rate=4f-4,
            actor_batch=direct ? 4 : 64, horizon=direct ? 64 : 32)
    dt = inv(Float32(hz))
    model = native ? NablaEngine.load_g1(xml; dt) : nothing
    skeleton = native ? model.task.skeleton : SM.load_skeleton(xml; tracked_body_names=SM.G1_TRACKED_BODIES)
    envs = native ? NablaEngine.Env[] : SM.MuJoCoEnv[]
    try
        for i in 1:(direct ? 2+config.actor_batch : 3)
            push!(envs, native ? NablaEngine.Env(model) : SM.MuJoCoEnv(xml; dt, skeleton))
        end
        env, probe = first(envs), last(envs)
        joint_order = model_order ? env.joint_names : nothing
        lib = SM.MotionLibrary([SM.load_motion(f, env; joint_order) for f in argv[6:end]])
        selection_lib = isempty(validation) ? lib :
            SM.MotionLibrary([SM.load_motion(f, env; joint_order) for f in validation])
        if !isempty(validation)
            allunique(selection_lib.clips) && isdisjoint(lib.clips,selection_lib.clips) ||
                error("validation motions must be distinct from each other and from training motions")
        end
        feet = [only(findall(==(side * "_ankle_roll_link"), SM.G1_TRACKED_BODIES)) for side in ("left","right")]
        tracker = Mimic.Tracker(recipe, envs[1:2], lib; config, feet, rng=MersenneTwister(seed), joint_names=env.joint_names, balance)
        mkpath(out)
        warmup = Mimic.collect!(tracker, smoke ? 24 : 64)
        evaluate(p, steps) = [Mimic.evaluate!(probe, p, lib; clip=i, steps)
            for i in eachindex(lib.clips)]
        assessments = NamedTuple[]
        function adapt(iteration)
            result = Mimic.refresh_curriculum!(tracker, probe; uniform_share)
            push!(assessments, (; iteration, result...))
            return result.evaluations
        end
        if direct && !isnothing(every)
            Mimic.save_policy(joinpath(out,"initial.jls"),Mimic.deploy(tracker))
        end
        before = isnothing(adapt_every) ? evaluate(Mimic.deploy(tracker),typemax(Int)) : adapt(0)
        candidates = NamedTuple[]
        online_candidates = NamedTuple[]
        best = 0
        best_path = joinpath(out, "best.jls")
        function consider(iteration)
            snapshot = Mimic.deploy(tracker)
            score = Mimic.evaluate_library!(probe, snapshot, selection_lib)
            push!(candidates, (; iteration, score...))
            # Only deployment scores participate in checkpoint selection.
            if paired
                online = Mimic.evaluate_library!(probe, Mimic.deploy(tracker; online=true), selection_lib)
                push!(online_candidates, (; iteration, online...))
            end
            if best == 0 || Mimic._prefer_candidate(score, candidates[best]; rank)
                best = length(candidates)
                Mimic.save_policy(best_path, snapshot)
            end
        end
        isnothing(every) || consider(0)
        saved_iterations = Int[]
        history = []
        for i in 1:count
            result = direct ? Mimic.nabla_iteration!(tracker, envs[3:end]; objective, delta) :
                Mimic.train_iteration!(tracker; collect_steps=smoke ? 8 : 16, probe_env=probe)
            push!(history, result)
            if !isnothing(adapt_every) && i < count && i % adapt_every == 0
                adapt(i)
            end
            if !isnothing(every) && (i % every == 0 || i == count)
                consider(i)
            end
            if !isnothing(save_every) && i < count && i % save_every == 0
                folder = joinpath(out,"snapshots",string(i))
                Mimic.save_policy(joinpath(folder,"policy.jls"),Mimic.deploy(tracker))
                paired && Mimic.save_policy(joinpath(folder,"online.jls"),Mimic.deploy(tracker; online=true))
                push!(saved_iterations,i)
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
            record = (; every, source=isempty(validation) ? "training" : "validation",
                       clips=basename.(isempty(validation) ? argv[6:end] : validation),
                       candidates, best_iteration=candidates[best].iteration, reload_matches=true)
            rank === :mean ? record : (; record..., rank)
        end
        report = (; name, smoke, pilot, fps=hz, threads=Threads.nthreads(), balance_clips, selection,
            warmup, history, before, prefix, evaluations,
            tracker.decay_at, updates, world_updates=tracker.world_opt.step,
            reload_matches=true)
        if direct
            nabla_update = (; objective, target_rms=delta, exploration, seed, config.horizon, config.gamma)
            if paired
                nabla_update = (; nabla_update..., policy_ema=recipe.decay)
                online = Mimic.deploy(tracker; online=true)
                online_path = Mimic.save_policy(joinpath(out,"online.jls"),online)
                trials = evaluate(Mimic.load_policy(online_path),typemax(Int))
                trials == evaluate(online,typemax(Int)) || error("online checkpoint reload changed deterministic evaluation")
                report = (; report..., online=(; evaluations=trials, reload_matches=true, candidates=online_candidates))
            end
            if !isnothing(save_every)
                report = (; report..., snapshots=(; every=save_every, iterations=saved_iterations))
            end
            report = (; report..., nabla_update)
        end
        if native
            solver = (; bodies=length(model.mass), joints=env.task.joints,
                points=length(model.contacts), substeps=env.task.decimation,
                model.contact.iterations, model.contact.friction, model.contact.erp, model.contact.cfm)
            report = (; report..., engine, gradient="discrete_adjoint", solver)
        end
        balance && (report = (; report..., controller="g1_balance"))
        if !isnothing(adapt_every)
            curriculum = (; every=adapt_every, uniform_share, source="training",
                          clips=basename.(argv[6:end]), history=assessments)
            report = (; report..., curriculum)
        end
        open(joinpath(out, "report.json"), "w") do io
            JSON3.pretty(io, report)
        end
        println(evaluations)
    finally
        foreach(close, envs)
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
