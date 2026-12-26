# Check each reward and post-step pose by running the archived controls through MuJoCo.
using BimanualACT
include("traces.jl")

function verify(env,zip,model,row)
    mat = read_track(zip,model,row)
    reset!(env,row.seed)
    @assert Float32.(pose(env)) == mat[1:23,1]
    for t in 1:row.steps
        r = step!(env,view(mat,24:37,t+1))
        @assert r == mat[38,t+1] && (r != 4 || t == row.steps)
        @assert Float32.(pose(env)) == mat[1:23,t+1]
    end
    @assert row.success || row.steps == 300
    row.steps
end

function main(dir)
    zip = ZipArchives.ZipReader(read(joinpath(dir,"trajectories.zip")))
    count = 0
    World() do env
        for model in MODELS
            rows = json(joinpath(dir,"$model.json"))
            @assert allunique(row.seed for row in rows)
            steps = sum(row->verify(env,zip,model,row), rows)
            count += length(rows)
            println(model, "  episodes=",length(rows), "  verified_steps=",steps)
        end
    end
    @assert length(ZipArchives.zip_names(zip)) == count
end
main(isempty(ARGS) ? RESULTS : only(ARGS))
