# Rebuild the offline comparison from two benchmark directories. No model or simulator required.
module ReadoutReport
using BimanualACT
import SHA
include("traces.jl")

function checked_episode(mat,row)
    row.steps == 300 && mat[38,1] == 0 || error("Incomplete trajectory")
    mat[17:23,1] == Float32.(cube_pose(row.seed)) || error("Wrong cube reset")
    rewards = Int.(mat[38,2:end])
    all(r->0<=r<=4,rewards) && row.first_success == something(findfirst(==(4),rewards),0) ||
        error("Inconsistent reward history")
    row.hold_steps isa Int && 0 <= row.hold_steps <= 300 &&
        row.left_hold === (row.hold_steps>=10) || error("Inconsistent hold count")
    for t in 301-row.hold_steps:300
        rewards[t]==4 && mat[19,t+1]>=0.1f0 || error("Impossible final hold")
    end
    isapprox(maximum(mat[19,102:end]),row.max_height;atol=1e-6) || error("Peak height mismatch")
    err = abs.(mat[24:37,2:end] .- expert_actions(cube_pose(row.seed)[1:2]...))
    mae = [sum(view(err,:,100j-99:100j))/1400 for j in 1:3]
    length(row.phase_mae)==3 && all(isapprox.(mae,row.phase_mae;atol=1e-6)) ||
        error("Phase tracking error mismatch")
    (;row...,rewards,height=mat[19,:],action_mae=vec(sum(err;dims=1))./14)
end

function checked_run(dir,initial)
    report = json(joinpath(dir,"comparison.json"))
    tracks = joinpath(dir,"trajectories.zip")
    bytes2hex(open(SHA.sha256,tracks)) == report.trajectories_sha || error("Trajectory digest mismatch")
    z = ZipArchives.ZipReader(read(tracks))
    names = [m.method for m in report.methods]
    names == ["raw","shared","query","phase","mean"] || error("Missing or reordered method")
    seeds = [9000:9011;15000:15011]
    ZipArchives.zip_nentries(z)==length(names)*length(seeds) || error("Unexpected trajectory count")
    report.updates == 3*report.config.demos*report.epoch || error("Update count mismatch")
    methods = map(report.methods) do m
        [r.seed for r in m.episodes]==seeds || error("Incorrect test seeds")
        m.best == argmin(r->r.validation.mae,m.sweep) || error("Incorrect ridge selection")
        for scores in (m.best.train,m.best.validation)
            length(scores.phase_mae)==3 && all(x->0<=x<Inf,scores.phase_mae) &&
                isapprox(scores.mae,sum(scores.phase_mae)/3;atol=1e-6) || error("Invalid error summary")
        end
        episodes = map(m.episodes) do row
            mat = read_track(z,m.method,row)
            get!(initial,row.seed,mat[1:23,1])==mat[1:23,1] || error("Different initial poses")
            checked_episode(mat,row)
        end
        (;method=m.method,best=m.best,episodes)
    end
    (;config=report.config,updates=report.updates,metrics=report.metrics,methods)
end

function render(first_dir,last_dir,path)
    initial = Dict{Int,Vector{Float32}}()
    a,b = checked_run(first_dir,initial),checked_run(last_dir,initial)
    a.config==b.config && a.updates<b.updates && length(a.metrics)<length(b.metrics) &&
        a.metrics == b.metrics[1:length(a.metrics)] || error("Unmatched training runs")
    template = read(joinpath(@__DIR__,"readouts.html"),String)
    data = replace(JSON3.write([a,b]),"<"=>"\\u003c")
    write(path,replace(template,"__READOUTS__"=>data))
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==3 || error("Usage: readout_report.jl FIRST LAST REPORT.html")
    render(ARGS...)
end
end
