# Assemble a local, single-file replay. The browser never runs a substitute policy.
import JSON3, ZipArchives
using PushT

const SOURCE = joinpath(@__DIR__, "..", "results")
readjson(file) = JSON3.read(read(file, String))
function main()
    out = isempty(ARGS) ? joinpath(@__DIR__, "..", "runs") : only(ARGS)
    mkpath(out)
    dir = isfile(joinpath(out, "evaluation.json")) ? out : SOURCE
    summary = readjson(joinpath(dir, "evaluation.json"))
    paths = if dir == SOURCE
        archive = ZipArchives.ZipReader(read(joinpath(dir, "trajectories.zip")))
        [JSON3.read(String(ZipArchives.zip_readentry(archive, "$(s.seed).json"))) for s in summary.episodes]
    else
        [readjson(joinpath(dir, "$(s.seed).json")) for s in summary.episodes]
    end
    for (run, row) in zip(paths, summary.episodes)
        @assert run.seed == row.seed && run.score == row.score
        @assert run.steps == length(run.targets) == length(run.overlaps) == length(run.poses)-1
    end
    reference = joinpath(dir, "python.json")
    isfile(reference) || (reference = joinpath(SOURCE, "python.json"))
    baseline = isfile(reference) ? readjson(reference) : []
    noise = joinpath(dir, "denoising.json")
    isfile(noise) || (noise = joinpath(SOURCE, "denoising.json"))
    samples = readjson(noise)
    @assert length(samples.paths) == 101
    payload = JSON3.write((; summary, paths, baseline, samples, keypoints=PushT.KEYPOINTS))
    html = read(joinpath(@__DIR__, "report.html"), String)
    output = joinpath(out, "PushT.html")
    write(output, replace(html, "__DATA__" => replace(payload, "<" => "\\u003c")))
    println(output)
end
main()
