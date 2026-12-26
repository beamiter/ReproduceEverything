# julia --project=. scripts/recovery_bench.jl [output_dir] [policy_dir]
using BimanualACT, LinearAlgebra
import SHA
isdefined(@__MODULE__, :read_track) || include("traces.jl")

# Fix all cases before either rollout. Only the intervention uses the seed to
# choose a direction. The two controllers receive the same initial RGB image.
function recovery_offset(seed)
    x,y = cube_pose(seed)
    iseven(seed) ? (x < 0.1 ? 0.03 : -0.03, 0.0) : (0.0, y < 0.5 ? 0.03 : -0.03)
end

function recovery_pair(env, policy, seed, zip)
    after_step = 30
    offset = recovery_offset(seed)
    once = recover_rollout(env,policy,seed;offset,recover=false)
    reobserve = recover_rollout(env,policy,seed;offset,recover=true)
    a,b = trace(once),trace(reobserve)
    size(a) == size(b) == (ENTRY_SIZE,301) && all(isfinite,a) && all(isfinite,b) ||
        error("Incomplete trajectories for seed $seed")
    # Column 1 is the reset. The displacement occurs AFTER column 31.
    a[:,1:after_step+1] == b[:,1:after_step+1] || error("Unequal prefix for seed $seed")
    for (name,data) in (("once",a),("reobserve",b))
        ZipArchives.zip_newfile(zip,entry(name,seed);compress=true)
        write(zip,data)
    end
    (;seed,after_step,offset,once=once.summary,reobserve=reobserve.summary,
      replanned=reobserve.replanned)
end

function recovery_bench(dir=joinpath(@__DIR__,"..","runs","recovery"),
                        policy_dir=joinpath(RESULTS,"handoff"))
    path = joinpath(policy_dir,"policy.zip")
    policy_sha = bytes2hex(open(SHA.sha256,path))
    policy_sha == json(joinpath(policy_dir,"training.json")).policy_sha ||
        error("Unexpected policy digest")
    policy = load_handoff(path)
    rows = NamedTuple[]
    controls = NamedTuple[]
    mktempdir(mkpath(dir)) do tmp
        World() do env
            ZipArchives.ZipWriter(joinpath(tmp,"trajectories.zip")) do zip
                for seed in 8000:8049
                    row = recovery_pair(env,policy,seed,zip)
                    push!(rows,(;row...,policy_sha))
                    if length(rows) % 10 == 0
                        println("Disturbed pairs completed: ",length(rows))
                        flush(stdout)
                    end
                end
            end
            # Fresh, disjoint seeds check for regressions from re-observing
            # a stationary cube. These episodes are not part of the paired test.
            for seed in 11000:11019
                control = recover_rollout(env,policy,seed;offset=(0.,0.),recover=true)
                push!(controls,(;control.summary...,replanned=control.replanned))
            end
        end
        for (name,data) in (("evaluation.json",rows),("undisturbed.json",controls))
            open(joinpath(tmp,name),"w") do io
                JSON3.pretty(io,data)
                println(io)
            end
        end
        for name in ("trajectories.zip","evaluation.json","undisturbed.json")
            mv(joinpath(tmp,name),joinpath(dir,name);force=true)
        end
    end
    scores(data) = (;success=count(r->r.success,data),left_hold=count(r->r.left_hold,data))
    (;pairs=length(rows),once=scores(getproperty.(rows,:once)),
      reobserve=scores(getproperty.(rows,:reobserve)),replanned=count(r->r.replanned,rows),
      controls=length(controls),undisturbed=scores(controls))
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    println(recovery_bench(ARGS...))
end
