# Offline companion to learning_curve.jl. Never deserialize the training checkpoint.
include("learning_curve.jl")
using .LearningCurve: json, folder, check_settings, transitions, read_track, JSON3, ZipArchives

function check_stage(stage,grid)
    stage.epoch isa Int && stage.updates isa Int && stage.updates == stage.epoch*cld(grid^2,32) ||
        error("Incorrect Adam update count")
    for value in (stage.valid_mae.raw,stage.valid_mae.readout)
        value isa Real && !(value isa Bool) && isfinite(value) && value >= 0 ||
            error("Invalid validation error")
    end
end

function curve_trial(row,mat)
    mat[38,1] == 0 || error("Unexpected reward before step 1")
    rewards = Int.(mat[38,2:end])
    all(r->0<=r<=4,rewards) && row.first_success == something(findfirst(==(4),rewards),0) ||
        error("Invalid reward history")
    row.hold_steps isa Int && 0 <= row.hold_steps <= row.steps &&
        row.left_hold === (row.hold_steps >= 10) || error("Inconsistent final hold")
    # Necessary conditions only. Confirm actual contacts with --replay.
    for t in row.steps-row.hold_steps+1:row.steps
        rewards[t] == 4 && mat[19,t+1] >= 0.1f0 || error("Impossible final hold at step $t")
    end
    (;row...,rewards,height=mat[19,:])
end

function curve_report(dir)
    report = json(joinpath(dir,"curve.json"))
    epochs = [s.epoch for s in report.stages]
    first(epochs) == 0 || error("Missing initialization")
    check_settings(epochs[2:end],report.start,report.n)
    seeds = report.start:report.start+report.n-1
    poses = Dict{Int,Vector{Float32}}()
    stages = map(report.stages) do stage
        check_stage(stage,report.config.grid)
        raw,readout = map((:raw,:readout)) do variant
            path = folder(dir,stage.epoch,variant)
            rows = json(joinpath(path,"evaluation.json"))
            [r.seed for r in rows] == seeds || error("Mismatched evaluation seeds")
            zip = ZipArchives.ZipReader(read(joinpath(path,"trajectories.zip")))
            ZipArchives.zip_nentries(zip) == length(rows) || error("Unexpected episode count")
            map(rows) do row
                row.steps == 300 || error("Incomplete trial")
                mat = read_track(zip,"scratch",row)
                get!(poses,row.seed,mat[1:23,1]) == mat[1:23,1] || error("Reset mismatch")
                curve_trial(row,mat)
            end
        end
        for key in (:success,:left_hold), (field,value) in pairs(transitions(raw,readout,key))
            stage[key][field] == value || error("Inconsistent paired $key totals")
        end
        (;stage...,raw,readout)
    end
    data = (;stages,examples=report.config.grid^2,validation=report.config.validation)
    template = read(joinpath(@__DIR__,"curve.html"),String)
    write(joinpath(dir,"Curve.html"),replace(template,"__CURVE__"=>replace(JSON3.write(data),"<"=>"\\u003c")))
end

if abspath(PROGRAM_FILE) == @__FILE__
    curve_report(only(ARGS))
end
