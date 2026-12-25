# Usage: julia -O0 --project=. scripts/train.jl php5 3 runs/php5 2 32 [--resume]
# On resume, 3 is the total number of iterations, including completed ones.
using SuperVisualMimic, JSON3, LinearAlgebra, Random, SHA
BLAS.set_num_threads(1)

# The checkpoint commits each iteration before appending the log. Keep a
# rolling digest of prior rows plus one recoverable row, even for long runs.
_row_digest(prefix, line) = bytes2hex(SHA.sha256(prefix * line))

function _resume_log(path, cp)
    isnothing(cp.metrics) && throw(ArgumentError("checkpoint has no metrics record"))
    prefix, tail, n = "", "", 0
    if isfile(path)
        open(path) do io
            for row in eachline(io; keep=true)
                n += 1
                if n < cp.iteration
                    prefix = _row_digest(prefix, row)
                elseif n == cp.iteration
                    tail = row
                else
                    throw(ArgumentError("extra rows in $path"))
                end
            end
        end
    end
    line = cp.metrics.line
    n >= cp.iteration-1 && prefix == cp.metrics.prefix && startswith(line, tail) ||
        throw(ArgumentError("metrics do not match checkpoint at iteration $(cp.iteration)"))
    if tail != line
        # Interrupted after the checkpoint rename or partway through append.
        open(path, "a") do io
            write(io, codeunits(line)[ncodeunits(tail)+1:end])
        end
    end
    _row_digest(prefix, line)
end

_snapshot_path(out, iteration) = joinpath(out,"snapshots",string(iteration),"vision.jls")

function _export_vision(out, t, iteration, snapshot::Bool)
    policy = vision_policy(t)
    SuperVisualMimic._atomic_serialize(joinpath(out,"vision.jls"), policy)
    if snapshot
        path = _snapshot_path(out, iteration)
        if !ispath(path)
            # Publish a complete numeric folder to concurrent scorers.
            parent = mkpath(dirname(dirname(path)))
            mktempdir(parent) do tmp
                cp(joinpath(out,"vision.jls"),joinpath(tmp,"vision.jls"))
                Base.Filesystem.rename(tmp,dirname(path))
            end
        end
    end
end

# score.jl scans *all* numeric snapshot folders, even when snapshotting
# is now disabled. Reject leftover snapshots from a different run.
function _check_snapshots(out,completed)
    dir = joinpath(out,"snapshots")
    isdir(dir) || return
    for name in readdir(dir)
        occursin(r"^[1-9][0-9]*$",name) || continue
        parse(Int,name) <= completed || error("snapshot $name is newer than iteration $completed")
    end
end

function train(set, iterations, out, batch, horizon; resume=false,
               wm_updates=parse(Int,get(ENV,"SVM_WM_UPDATES",string(TrainingConfig().wm_updates))),
               snapshot_interval=parse(Int,get(ENV,"SVM_SNAPSHOT_INTERVAL","0")))
    iterations > 0 && horizon > 0 || error("positive iterations and horizon required")
    wm_updates > 0 || error("SVM_WM_UPDATES must be positive")
    snapshot_interval >= 0 || error("SVM_SNAPSHOT_INTERVAL must be nonnegative")
    folder = Dict("php5"=>"php_g1_npz_split", "parkour16"=>"php_stage6_split")[set]
    dir = joinpath(SuperVisualMimic.asset_root(),folder,"train")
    isdir(dir) || error("run scripts/download.jl $set first")
    paths = filter(x -> endswith(x,".npz"),readdir(dir;join=true))
    width = get(ENV,"SVM_WIDTH","compact")
    width in ("compact","full") || error("SVM_WIDTH must be compact or full")
    residual = get(ENV,"SVM_JOINT_RESIDUAL","0")
    residual in ("0","1") || error("SVM_JOINT_RESIDUAL must be 0 or 1")
    joint_residual = residual == "1"
    recipe = get(ENV,"SVM_RECIPE","ours")
    recipe in ("ours","no-tracker") || error("SVM_RECIPE must be ours or no-tracker")
    mode = recipe == "ours" ? :ours : :no_tracker
    cfg = width == "full" ?
        TrainingConfig(; horizon,wm_updates,recipe=mode,actor_hidden=(2048,1024,512,256),feature_dim=128,
                       dynamics_hidden=(2048,2048,2048),critic_hidden=(256,128)) :
        TrainingConfig(; horizon,wm_updates,recipe=mode)
    SuperVisualMimic._tracker_count(cfg,batch)
    checkpoint = joinpath(out,"checkpoint.jls")
    policy = joinpath(out,"vision.jls")
    logfile = joinpath(out,"metrics.jsonl")
    for path in (checkpoint,policy,logfile)
        islink(path) && error("refusing to write through symlink $path")
        ispath(path) && !resume && error("$path already exists, use --resume or a new directory")
    end
    manifest = training_manifest(paths)
    cp = resume ? load_checkpoint(checkpoint; set,batch,manifest,config=cfg,joint_residual) : nothing
    completed = resume ? cp.iteration : 0
    completed <= iterations || error("target precedes completed iteration $completed")
    _check_snapshots(out,completed)
    mkpath(out)
    s = Simulator()
    try
        if resume
            t, sampler = cp.trainer, cp.sampler
            lengths = diff([0; sampler.ends])
            prefix = _resume_log(logfile, cp)
            # Early checkpoints did not store their snapshot schedule.
            # Only for those, fall back to the requested interval.
            due = snapshot_interval > 0 && completed > 0 && completed % snapshot_interval == 0
            _export_vision(out,t,completed,get(cp.metrics,:snapshot,due))
        else
            t = Trainer(s; config=cfg, seed=1,joint_residual)
            lengths = [load_clip(path,s.meta;variant=0).frames for path in paths]
            all(>(cfg.wm_steps),lengths) || error("shorter clip than model window")
            sampler = ReturnSampler(lengths; gamma=cfg.gamma,max_step_reward=5f0*t.task.dt)
            prefix = ""
        end
        for iteration in completed+1:iterations
            samples = [sample_start(t.rng,sampler) for _ in 1:batch]
            clip_ids = first.(samples)
            starts = min.(last.(samples), lengths[clip_ids] .- cfg.wm_steps)
            variants = rand(t.rng,0:7,batch)
            clips = [load_clip(paths[i],s.meta;variant=v) for (i,v) in zip(clip_ids,variants)]
            result = train_iteration!(t,s,clips; starts,sampler,clip_ids)
            metrics = (;iteration, set, batch, horizon, recipe, width, wm_updates, joint_residual,
                       clips=[c.name for c in clips],
                       starts, variants, result...)
            line = JSON3.write(metrics) * "\n"
            snapshot = snapshot_interval > 0 && iteration % snapshot_interval == 0
            save_checkpoint(checkpoint, t, sampler; iteration,set,batch,manifest,
                            metrics=(; prefix,line,snapshot))
            open(logfile,"a") do log
                write(log,line)
            end
            prefix = _row_digest(prefix, line)
            _export_vision(out,t,iteration,snapshot)
            print(line)
            flush(stdout)
        end
    finally
        close(s)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    args = filter(!=("--resume"), ARGS)
    length(args) <= 5 && !any(startswith("--"), args) && count(==("--resume"), ARGS) <= 1 ||
        error("usage: train.jl [set iterations out batch horizon] [--resume]")
    train(get(args,1,"php5"),parse(Int,get(args,2,"1")),get(args,3,"runs/train"),
          parse(Int,get(args,4,"2")),parse(Int,get(args,5,"32")); resume="--resume" in ARGS)
end
