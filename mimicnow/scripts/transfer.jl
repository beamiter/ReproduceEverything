using MimicNow, JSON3, SHA, LinearAlgebra
BLAS.set_num_threads(1)

"""Separate transfer experiment. Each pair of trials has the same reference and reset."""
function compare(out,terrain_path,raw,corrected)
    ispath(out) && error("choose a new output directory")
    actor = load_actor(checkpoint())
    clearance = load_clearance(g1_root())
    boxes = JSON3.read(read(terrain_path,String)).boxes
    length(boxes)==3 || error("expected three Holosoma climb boxes")
    clips = load_motion.([raw,corrected])
    length(clips[1])==length(clips[2]) || error("unaligned clips")
    rows = NamedTuple[]
    mkpath(out)
    for (terrain,geometry) in (("flat",()),("climb",boxes))
        sim = Simulator(;boxes=geometry)
        try
            for (tag,frames) in zip(("raw","corrected"),clips)
                r = evaluate(sim,actor,frames;clearance)
                z = abs(r.states[end].p[3]-r.reference[end].p[3])
                tilt = abs(r.states[end].R[3,3]-r.reference[end].R[3,3])
                row = (;terrain,reference=tag,r.stats...,end_height_error=z,end_tilt_error=tilt)
                println(JSON3.write(row))
                push!(rows,row)
                save_replay(joinpath(out,terrain*"_"*tag*".npz"),r)
            end
        finally
            close(sim)
        end
    end
    report = (;seed=actor.seed,model_sha256=ACTOR_SHA256[1],boxes,
              input_sha256=[bytes2hex(sha256(read(path))) for path in (raw,corrected)],trials=rows)
    open(joinpath(out,"transfer.json"),"w") do io
        JSON3.pretty(io,report)
        println(io)
    end
end

length(ARGS)==4 || error("transfer.jl NEW_DIR TERRAIN.json RAW.npz CORRECTED.npz")
compare(ARGS...)
