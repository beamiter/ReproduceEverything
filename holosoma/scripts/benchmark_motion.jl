# Pair every window from a common standing reset. A separate full-length
# rollout in training.json always terminates at the first fall.
include("train.jl")

function segments(p,expected,path,terrain)
    s = Simulator(p;terrain)
    try
        n = size(p.clip,2)
        # Preserve the complete uninterrupted rollout, including the terminal pose.
        poses = Vector{Float64}[]
        function record(t,x,cmd,out,next)
            t==0 && push!(poses,x[1:36])
            push!(poses,next[1:36])
        end
        @assert rollout(s;record) == expected
        write(path,JSON3.write((;joints=p.names,poses))*"\n")
        [rollout(s;start_frame=t,steps=min(128,n-t)) for t in 0:128:n-1]
    finally
        close(s)
    end
end

function benchmark_motion(motion,dir;terrain=:flat)
    ispath(dir) && error("output already exists")
    mkpath(dir)
    results = NamedTuple[]
    for name in (:dance_ppo,:dance_fastsac)
        p = load_policy(name;motion)
        n = size(p.clip,2)
        rounds = max(2,cld(n,128))
        dest = joinpath(dir,String(name))
        continuous = train(name,dest,rounds,nothing;motion,terrain)
        warm,retry = dest*"-warm",dest*"-resumed"
        split = rounds ÷ 2
        a = train(name,warm,split,nothing;motion,terrain)
        b = train(name,retry,rounds-split,joinpath(warm,"trainer.jls");motion,terrain)
        @assert [a.rows;b.rows] == continuous.rows
        @assert b.after == continuous.after && b.actor_sha256 == continuous.actor_sha256
        @assert read(joinpath(retry,"actor.onnx")) == read(joinpath(dest,"actor.onnx"))
        tuned = restore_trainer(joinpath(dest,"trainer.jls"),terrain).policy
        @assert tuned.clip == p.clip
        start = segments(p,continuous.before,joinpath(dest,"before.json"),terrain)
        after = segments(tuned,continuous.after,joinpath(dest,"after.json"),terrain)
        # Compare actions independently of the reference outputs in ONNX Runtime.
        probes = [(obs=x,action=predict(tuned,x)) for x in
                  [randn(Xoshiro(i),Float32,154) for i in 1:12]]
        write(joinpath(dest,"probes.json"),JSON3.write(probes))
        windows = [(start_frame=r.start_frame,requested=r.requested,
                    before=r.steps,after=q.steps,fell_before=r.fell,fell_after=q.fell)
                   for (r,q) in zip(start,after)]
        @assert sum(w.requested for w in windows)==n
        entry = (;name,frames=n,rounds,actor_sha256=continuous.actor_sha256,
                        motion_sha256=continuous.motion_sha256,resume_matches=true,
                        before=continuous.before,after=continuous.after,windows)
        push!(results,terrain === :flat ? entry : (;entry...,terrain,spawn=continuous.spawn))
        println("Verified $name")
        flush(stdout)
    end
    write(joinpath(dir,"comparison.json"),JSON3.write(results)*"\n")
end
args,terrain = terrain_args(ARGS)
length(args)==2 || error("benchmark_motion.jl MOTION.npz NEW_OUTPUT_DIR [--terrain flat|climb]")
benchmark_motion(args...;terrain)
