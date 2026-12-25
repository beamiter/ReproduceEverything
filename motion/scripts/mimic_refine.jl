#!/usr/bin/env julia
module MimicRefinement
using MotionControl, Random, JSON3, SHA
const SM = SuperMimic
digest(file) = bytes2hex(open(sha256, file))

function options(args)
    argv, tests = String[], String[]
    seed = engine = nothing
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in ("--test", "--seed", "--engine")
            i += 1
            i <= length(args) && !startswith(args[i], "--") || error("missing value for $arg")
            if arg == "--engine"
                isnothing(engine) || error("duplicate --engine")
                engine = args[i]
                engine in ("native","mujoco") || error("--engine expects native or mujoco")
            elseif arg == "--test"
                push!(tests, args[i])
            else
                isnothing(seed) || error("duplicate --seed")
                seed = parse(Int, args[i])
                seed >= 0 || error("seed must be nonnegative")
            end
        elseif arg != "--model-order"
            startswith(arg, "--") && error("unknown flag $arg")
            push!(argv, arg)
        end
        i += 1
    end
    length(argv) >= 6 ||
        error("usage: mimic_refine.jl [--engine native|mujoco] [--model-order] [--seed N] [--test FILE]... XML FPS GENERATIONS OUTDIR POLICY.jls TRAIN.npz ...")
    xml, fps, rounds, out, checkpoint = argv[1:5]
    hz, generations = parse(Int, fps), parse(Int, rounds)
    hz > 0 && generations > 0 || error("fps and generations must be positive")
    (ispath(out) || islink(out)) && error("choose a fresh output directory")
    train = argv[6:end]
    allunique(digest.(vcat(train, tests))) || error("use distinct training and test files")
    return (; xml, hz, generations, out, checkpoint, train, tests, seed=something(seed,215),
             engine=something(engine,"mujoco"),model_order="--model-order" in args)
end

function main(args)
    (; xml, hz, generations, out, checkpoint, train, tests, seed, engine, model_order) = options(args)
    policy = Mimic.load_policy(checkpoint)
    dt = inv(Float32(hz))
    env = if engine == "native"
        NablaEngine.Env(NablaEngine.load_g1(xml;dt))
    else
        skeleton = SM.load_skeleton(xml; tracked_body_names=SM.G1_TRACKED_BODIES)
        SM.MuJoCoEnv(xml; dt, skeleton)
    end
    try
        joint_order = model_order ? env.joint_names : nothing
        load(files) = SM.MotionLibrary([SM.load_motion(f, env; joint_order) for f in files])
        library = load(train)
        held = isempty(tests) ? nothing : load(tests)
        allunique(library.clips) || error("duplicate decoded training motions")
        if !isnothing(held)
            allunique(held.clips) || error("duplicate decoded test motions")
            any(x -> x in library.clips, held.clips) && error("test motion also occurs in training")
        end
        search = (; generations, population=16, elites=4, sigma=0.025, limit=0.08)
        fit = Mimic.cem_refine!(env, policy, library; search..., rng=MersenneTwister(seed))
        mkpath(dirname(abspath(out)))
        mkdir(out)
        path = Mimic.save_policy(joinpath(out, "policy.jls"), fit.policy)
        loaded = Mimic.load_policy(path)
        evaluate(p, lib) = Mimic.evaluate_library!(env, p, lib)
        evaluate(loaded, library) == fit.after || error("reloaded policy changed training scores")
        test = if !isnothing(held)
            after = evaluate(loaded, held)
            evaluate(fit.policy, held) == after || error("reloaded policy changed test scores")
            (; clips=basename.(tests), before=evaluate(policy, held), after)
        end
        report = (; method=policy.method, fps=hz, seed, search, clips=basename.(train),
            source_sha256=digest(checkpoint), checkpoint_sha256=digest(path),
            joints=env.joint_names, offset_rad=fit.offset, fit.before, fit.history, fit.after,
            test, reload_matches=true)
        if engine == "native" || policy.head isa Mimic.G1Balance
            report = (; report..., engine, balance=policy.head isa Mimic.G1Balance)
        end
        open(joinpath(out, "report.json"), "w") do io
            JSON3.pretty(io, report)
        end
        println("Training ", fit.before.evaluations, " -> ", fit.after.evaluations)
        isnothing(test) || println("Test ", test.before.evaluations, " -> ", test.after.evaluations)
    finally
        close(env)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
