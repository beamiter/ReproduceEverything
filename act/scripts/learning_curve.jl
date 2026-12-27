# Julia CPU experiment. All checkpoints loaded here are created by this invocation.
module LearningCurve
include("train.jl")
include("ablate.jl")
include("verify_handoff.jl")

function check_settings(epochs, start, n)
    !isempty(epochs) && all(>(0),epochs) && issorted(epochs) && allunique(epochs) ||
        throw(ArgumentError("Expected strictly increasing positive epochs"))
    0 <= start <= typemax(UInt32) && 1 <= n <= Int(typemax(UInt32))-start+1 ||
        throw(ArgumentError("Expected a nonempty range of UInt32 seeds"))
    nothing
end

# Pausing and resuming preserves the learning-rate schedule of a single run.
# Do not pass user-supplied serialized Julia checkpoints to this experiment.
function snapshots(dir, epochs; grid=14, validation=64)
    models = ScratchACT[]
    for epoch in epochs
        train(dir; epochs=last(epochs), stop_at=epoch, grid, validation, resume=!isempty(models))
        saved = load_learner(joinpath(dir,"progress.jls"))
        last(saved.metadata.history).epoch == epoch &&
            saved.model.step == epoch*cld(grid^2,32) || error("Unexpected checkpoint at epoch $epoch")
        push!(models,saved.model)
    end
    (;policies,config,policy_sha) = ablation_policies(dir)
    pushfirst!(models,policies.random.model)
    data = demonstrations(grid,validation;seed=config.seed)
    data.mean == policies.final.mean && data.scale == policies.final.scale ||
        error("Training and deployment normalization disagree")
    (;models,data,config,policy_sha,final=policies.final)
end

function variants(m,data)
    !haskey(m.params,:calibration) && !haskey(m.params,:skip) ||
        throw(ArgumentError("Expected uncalibrated decoder features without an input skip"))
    raw = HandoffPolicy(m,data.mean,data.scale)
    readout = HandoffPolicy(fit_decoder!(deepcopy(m),data.X,data.Y;ridge=1e-5),data.mean,data.scale)
    (;raw,readout)
end

function transitions(a,b,key)
    length(a) == length(b) > 0 && all(a[i].seed == b[i].seed for i in eachindex(a)) &&
        allunique(r.seed for r in a) || throw(ArgumentError("Expected matching unique seeds"))
    before = [r[key] for r in a]
    after = [r[key] for r in b]
    (;raw=count(before),readout=count(after),gained=count(after .& .!before),lost=count(before .& .!after))
end

folder(dir,epoch,variant) = joinpath(dir,"epoch-$epoch",String(variant))

function score(env,dir,epoch,policies,data,seeds)
    initial = Dict{Int,Vector{Float64}}()
    results = map(collect(pairs(policies))) do (variant,p)
        out = mkpath(folder(dir,epoch,variant))
        rows = NamedTuple[]
        ZipArchives.ZipWriter(joinpath(out,"trajectories.zip")) do zip
            for seed in seeds
                r = rollout(env,p,seed)
                get!(initial,seed,first(r.poses)) == first(r.poses) || error("Reset mismatch at $seed")
                r.summary.steps == length(r.rewards) == 300 || error("Incomplete trial at $seed")
                push!(rows,r.summary)
                ZipArchives.zip_newfile(zip,entry("scratch",seed);compress=true)
                write(zip,trace(r))
            end
        end
        open(joinpath(out,"evaluation.json"),"w") do io
            JSON3.pretty(io,rows)
        end
        (;rows,mae=prediction_mae(p,data.validX,data.validY))
    end
    a,b = results
    (;epoch,updates=policies.raw.model.step,valid_mae=(raw=a.mae,readout=b.mae),
      success=transitions(a.rows,b.rows,:success),left_hold=transitions(a.rows,b.rows,:left_hold))
end

function new_directory(dir)
    ispath(dir) && throw(ArgumentError("Choose a new output directory"))
    mkpath(dirname(abspath(dir)))
    mkdir(dir)
end

function experiment(dir; epochs=[1,10,40,120],start=12000,n=20)
    check_settings(epochs,start,n)
    new_directory(dir)
    (;models,data,config,policy_sha,final) = snapshots(joinpath(dir,"train"),epochs)
    stages = NamedTuple[]
    World() do env
        for (epoch,m) in zip([0;epochs],models)
            policies = variants(m,data)
            if epoch == last(epochs)
                policies.readout.model.params == final.model.params ||
                    error("Final refit differs from the deployed policy")
            elseif epoch == 0
                save_handoff(joinpath(dir,"random-readout.zip"),policies.readout)
            end
            stage = score(env,dir,epoch,policies,data,start:start+n-1)
            push!(stages,stage)
            println(stage)
            flush(stdout)
        end
    end
    report = (;config,policy_sha,ridge=1e-5,start,n,stages)
    open(joinpath(dir,"curve.json"),"w") do io
        JSON3.pretty(io,report)
    end
    report
end

# Replay saved actions without loading the training checkpoint or a neural network.
function replay(dir)
    report = json(joinpath(dir,"curve.json"))
    epochs = [s.epoch for s in report.stages]
    first(epochs) == 0 || error("Missing initialization")
    check_settings(epochs[2:end],report.start,report.n)
    count_steps = 0
    for stage in report.stages
        a,b = map((:raw,:readout)) do variant
            path = folder(dir,stage.epoch,variant)
            rows = json(joinpath(path,"evaluation.json"))
            [r.seed for r in rows] == report.start:report.start+report.n-1 ||
                error("Mismatched evaluation seeds")
            count_steps += verify_handoff(path).steps
            rows
        end
        for key in (:success,:left_hold)
            for (field,value) in pairs(transitions(a,b,key))
                stage[key][field] == value || error("Incorrect paired $key totals")
            end
        end
    end
    (;stages=length(epochs),episodes=count_steps÷300,steps=count_steps)
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    if length(ARGS)==2 && first(ARGS)=="--replay"
        println(replay(last(ARGS)))
    else
        1 <= length(ARGS) <= 4 && first(ARGS)!="--replay" ||
            error("Usage: learning_curve.jl OUT [EPOCHS [START [COUNT]]] | --replay OUT")
        epochs = length(ARGS)>1 ? parse.(Int,split(ARGS[2],',')) : [1,10,40,120]
        start = length(ARGS)>2 ? parse(Int,ARGS[3]) : 12000
        n = length(ARGS)>3 ? parse(Int,ARGS[4]) : 20
        experiment(first(ARGS);epochs,start,n)
    end
end
end
