using Base64
include("traces.jl")

function report(dir,out)
    scene = ZipArchives.ZipReader(read(joinpath(RESULTS,"scene.zip")))
    zip = ZipArchives.ZipReader(read(joinpath(dir,"trajectories.zip")))
    model = Dict{String,Any}()
    for key in MODELS
        rows = json(joinpath(dir,"$key.json"))
        refs = joinpath(dir,"python","$key.json")
        python = isfile(refs) ? Dict(row.seed=>row.success for row in json(refs)) : Dict()
        model[key] = map(rows) do row
            mat = read_track(zip,key,row)
            frames = base64encode(vec(reinterpret(UInt8,mat[1:23,:])))
            (;row..., frames, rewards=Int.(mat[38,:]), python=get(python,row.seed,nothing))
        end
    end
    @assert getproperty.(model["lerobot"],:seed) == getproperty.(model["original"],:seed)
    payload = JSON3.write((;model,scene=JSON3.read(String(ZipArchives.zip_readentry(scene,"scene.json")))))
    html = read(joinpath(@__DIR__,"report.html"),String)
    mkpath(out)
    path = joinpath(out,"ACT.html")
    write(path,replace(html,"__TRAJECTORIES__"=>replace(payload,"<"=>"\\u003c")))
    println(path)
end

out = isempty(ARGS) ? joinpath(@__DIR__,"..","runs") : only(ARGS)
report(isfile(joinpath(out,"trajectories.zip")) ? out : RESULTS, out)
