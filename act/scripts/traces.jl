import JSON3, ZipArchives

const RESULTS = joinpath(@__DIR__, "..", "results")
const MODELS = ("lerobot","original")
const ENTRY_SIZE = 38  # 23 qpos values, 14 executed controls, one contact reward
json(path) = JSON3.read(read(path,String))
entry(model,seed) = "$model/$seed.f32"

function trace(r)
    n = r.summary.steps
    @assert length(r.poses) == n+1 && length(r.actions) == n == length(r.rewards)
    mat = zeros(Float32,ENTRY_SIZE,n+1)
    for i in 1:n+1
        mat[1:23,i] .= r.poses[i]
        if i > 1
            mat[24:37,i] .= r.actions[i-1]
            mat[38,i] = r.rewards[i-1]
        end
    end
    mat
end

function read_track(zip,model,row)
    bytes = ZipArchives.zip_readentry(zip,entry(model,row.seed))
    mat = reshape(reinterpret(Float32,bytes),ENTRY_SIZE,row.steps+1)
    @assert all(isfinite,mat) && 1 <= row.steps <= 300
    @assert maximum(mat[38,:]) == row.peak && sum(mat[38,:]) == row.total
    @assert (row.peak == 4) == row.success
    mat
end
