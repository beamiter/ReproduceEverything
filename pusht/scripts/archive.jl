# Store only the recorded numerical trajectories, with no executable code.
import JSON3, ZipArchives
dir = isempty(ARGS) ? joinpath(@__DIR__, "..", "runs") : only(ARGS)
summary = JSON3.read(read(joinpath(dir, "evaluation.json"), String))
ZipArchives.ZipWriter(joinpath(dir, "trajectories.zip")) do zip
    for row in summary.episodes
        name = "$(row.seed).json"
        ZipArchives.zip_newfile(zip, name; compress=true)
        write(zip, read(joinpath(dir, name)))
    end
end
