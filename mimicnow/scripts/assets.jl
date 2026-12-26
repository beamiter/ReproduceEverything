using MimicNow, Downloads, SHA

const REV = "5b88138e0ceebb16f29b692da0d216090c216c86"
const BASE = "https://raw.githubusercontent.com/wangyenjen/MimicNow/$REV"
digest(file) = open(io->bytes2hex(sha256(io)),file)
function fetch_file(path,hash)
    file = joinpath(asset_root(),path)
    if isfile(file)
        digest(file)==hash || error("checksum mismatch, refusing to replace $file")
        return
    end
    mkpath(dirname(file))
    tmp,io = mktemp(dirname(file))
    close(io)
    try
        for attempt in 1:3
            try
                Downloads.download("$BASE/$path",tmp;timeout=180)
                digest(tmp)==hash || error("checksum mismatch: $path")
                mv(tmp,file)
                return
            catch
                attempt==3 && rethrow()
                sleep(attempt)
            end
        end
    finally
        isfile(tmp) && rm(tmp)
    end
end

seeds = isempty(ARGS) ? [0] : parse.(Int,ARGS)
all(s->s in 0:9,seeds) || error("choose seeds 0-9")
files = [("checkpoints/mimicnow_seed$s.pt",ACTOR_SHA256[s+1]) for s in unique(seeds)]
for line in eachline(joinpath(@__DIR__,"..","data","assets.sha256"))
    hash,name = split(line)
    push!(files,("data/g1_description/$name",hash))
end
asyncmap(x->fetch_file(x...),files;ntasks=4)
println("Verified $(length(files)) files at $(asset_root())")
