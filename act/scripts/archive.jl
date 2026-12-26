include("traces.jl")

function archive(dir)
    tmp = tempname(dir)
    ZipArchives.ZipWriter(tmp) do zip
        for model in MODELS, row in json(joinpath(dir,"$model.json"))
            r = json(joinpath(dir,model,"$(row.seed).json"))
            @assert r.model == model && r.summary == row
            ZipArchives.zip_newfile(zip,entry(model,row.seed);compress=true)
            write(zip, trace(r))
        end
    end
    mv(tmp,joinpath(dir,"trajectories.zip");force=true)
end
archive(isempty(ARGS) ? joinpath(@__DIR__,"..","runs") : only(ARGS))
