using MimicNow, LinearAlgebra, Random, JSON3
BLAS.set_num_threads(1)

# A small, deterministic closed loop. Only simulator transitions are added to replay.
function main(out,checkpoint_path,world_path,paths)
    ispath(out) && error("choose a new output directory")
    rng = Xoshiro(0)
    actor = load_actor(checkpoint_path)
    clips = load_motion.(paths)
    names = [splitext(basename(p))[1] for p in paths]
    c = Curriculum(length.(clips);names,warmup=0,clusters=reference_clusters(clips))
    clearance = load_clearance(g1_root())
    sim = Simulator()
    try
        mkpath(out)
        runs = [evaluate(sim,actor,clip;clearance,curriculum=c,clip=i) for (i,clip) in enumerate(clips)]
        report = (; names, initial=[r.stats for r in runs])
        if world_path=="fit"
            wm,training = fit_world(runs;rng)
            save_world(joinpath(out,"world.npz"),wm)
        else
            wm,training = load_world(world_path),nothing
        end
        result = screen_world!(c,wm,actor,clips)
        screen = (;result.score,result.risk,result.body_peak,result.peak_frame,flagged=result.failed)
        episodes = NamedTuple[]
        for i in 1:6
            plan = sample_reset(rng,c)
            run = evaluate(sim,actor,clips[plan.clip];clearance,curriculum=c,plan)
            save_replay(joinpath(out,"episode$i.npz"),run)
            row = (;name=names[plan.clip],mode=plan.mode,carried=!isnothing(plan.carried),run.stats...)
            push!(episodes,row)
            push!(runs,run)
            println(JSON3.write(row))
            flush(stdout)
        end
        # Refit on the expanded simulator replay, then rerun the same frozen policy.
        updated,refit = fit_world(runs;rng)
        save_world(joinpath(out,"updated.npz"),updated)
        after = screen_world!(c,updated,actor,clips)
        report = (;report...,training,screen,episodes,refit,updated_score=after.score)
        open(joinpath(out,"curriculum.json"),"w") do io
            JSON3.pretty(io,report)
            println(io)
        end
    finally
        close(sim)
    end
end
length(ARGS)>=4 || error("curriculum.jl NEW_DIR ACTOR fit|WORLD.npz MOTION [MOTION ...]")
main(ARGS[1],ARGS[2],ARGS[3],ARGS[4:end])
