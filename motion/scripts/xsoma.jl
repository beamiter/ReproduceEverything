#!/usr/bin/env julia
using MotionControl, JSON3, Random

function command_profile(env, terrain, policy)
    # Stand, accelerate, arc left, sidestep while turning right, then stop.
    commands = ((steps=50, velocity=(0,0,0)),
                (steps=150,velocity=(0.4,0,0)),
                (steps=100,velocity=(0.1,0,0.5)),
                (steps=100,velocity=(0,-0.25,-0.5)),
                (steps=100,velocity=(0,0,0)))
    return XSoma.evaluate_profile!(env,terrain,policy,commands)
end

function main(args)
    smoke = "--smoke" in args
    profile = "--command-profile" in args
    progressive = "--curriculum" in args
    argv = filter(x -> !(x in ("--smoke","--command-profile","--curriculum")),args)
    length(argv) == 3 || error("usage: xsoma.jl [--smoke] [--command-profile] [--curriculum] G1.xml ITERATIONS OUTDIR")
    xml, iterations, out = argv
    rounds = parse(Int, iterations)
    rounds > 0 && !ispath(out) || error("use a positive count and a new output directory")
    rng = MersenneTwister(42)
    blocks = rand(rng, Float32[0,0.01,0.02,0.03], 10, 10)
    blocks[5:6,5:6] .= 0f0
    terrain = XSoma.Terrain(blocks; origin=(-1.25f0,-1.25f0))
    curriculum = !progressive ? nothing : smoke ?
        XSoma.CommandCurriculum(ramp_steps=24,hold_steps=8) : XSoma.CommandCurriculum()
    cfg = smoke ? XSoma.Config(;hidden=(24,24),batch=4,window=2,capacity=1024,curriculum) :
        XSoma.Config(;curriculum)
    envs = SuperMimic.MuJoCoEnv[]
    try
        for _ in 1:3
            push!(envs,XSoma.environment(xml,terrain))
        end
        trainer = XSoma.Trainer(envs[1:2], terrain; config=cfg, rng)
        mkpath(out)
        function evaluate(p, steps)
            commands = (Float32[0,0,0], Float32[0.4,0,0], Float32[0.1,0.2,0.3])
            return [XSoma.evaluate!(last(envs),terrain,p; steps,velocity=v,
                origin=i==3 ? (0.375f0,0.375f0) : (0f0,0f0)) for (i,v) in pairs(commands)]
        end
        before = evaluate(trainer.policy,500)
        profile_before = profile ? command_profile(last(envs),terrain,trainer.policy) : nothing
        warmup = XSoma.collect!(trainer,16)
        history = []
        for i in 1:rounds
            result = XSoma.train_iteration!(trainer)
            push!(history,result)
            println("iteration=$i ",result)
            flush(stdout)
        end
        trainer.actor_opt.step > 0 || error("no valid training windows")
        path = XSoma.save_policy(joinpath(out,"policy.jls"),trainer.policy)
        loaded = XSoma.load_policy(path)
        evaluations = evaluate(loaded,500)
        evaluations == evaluate(trainer.policy,500) || error("reload changed velocity evaluation")
        prefix = evaluate(loaded,50)
        report = (; smoke, cfg.horizon, tiles=length(XSoma.tiles(terrain)), warmup, history,
            before, prefix, evaluations, updates=trainer.actor_opt.step, world_updates=trainer.world_opt.step, reload_matches=true)
        if progressive
            report = (; report..., curriculum=(; curriculum.initial_scale, curriculum.ramp_steps,
                curriculum.hold_steps, curriculum.stand_probability))
        end
        if profile
            after = command_profile(last(envs),terrain,loaded)
            after == command_profile(last(envs),terrain,trainer.policy) ||
                error("reload changed command profile evaluation")
            report = (; report..., command_profile=(; before=profile_before, after, reload_matches=true))
        end
        open(joinpath(out,"report.json"),"w") do io
            JSON3.pretty(io,report)
        end
        println(evaluations)
    finally
        foreach(close,envs)
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
