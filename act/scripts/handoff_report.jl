# julia --project=. scripts/handoff_report.jl [run_directory]
# The optional run directory supplies the scratch results and receives Handoff.html.
# Without it, use the saved evaluation in results/handoff and write to runs/.
using Base64
isdefined(@__MODULE__, :read_track) || include("traces.jl")

function encode_frame_data(r, mat)
    frames = base64encode(vec(reinterpret(UInt8,mat[1:23,:])))
    (;r..., frames, rewards=Int.(mat[38,:]))
end

function handoff_report(dir=joinpath(RESULTS,"handoff"), out=dir)
    trained = ZipArchives.ZipReader(read(joinpath(dir,"trajectories.zip")))
    baseline = ZipArchives.ZipReader(read(joinpath(RESULTS,"trajectories.zip")))
    history = json(joinpath(dir,"training.json"))
    epochs = [r.epoch for r in history.history]
    isempty(epochs) && error("Missing training history")
    issorted(epochs) && allunique(epochs) || error("Expected strictly increasing epochs")
    all(r -> all(x -> isfinite(x) && x >= 0, (r.train_mae,r.valid_mae)), history.history) ||
        error("Expected finite, nonnegative mean absolute errors")
    rows = json(joinpath(dir,"evaluation.json"))
    isempty(rows) && error("Missing evaluation episodes")
    allunique(r.seed for r in rows) || error("Duplicate scratch seed")
    refs = Dict(r.seed=>r for r in json(joinpath(RESULTS,"lerobot.json")))
    pairs = map(rows) do r
        haskey(refs,r.seed) || error("No archived LeRobot trajectory for seed $(r.seed)")
        ref = refs[r.seed]
        a = read_track(trained,"scratch",r)
        b = read_track(baseline,"lerobot",ref)
        a[1:23,1] == b[1:23,1] || error("Initial poses differ for seed $(r.seed)")
        r.steps == 300 || error("Scratch trajectories must continue through step 300")
        hit = findfirst(==(4), view(a,38,:))
        r.first_success == (isnothing(hit) ? 0 : hit-1) || error("Incorrect first_success")
        0 <= r.hold_steps <= r.steps && r.left_hold == (r.hold_steps >= 10) ||
            error("Incorrect final hold duration")
        for i in (size(a,2)-r.hold_steps+1):size(a,2)
            a[38,i] == 4 && a[19,i] >= 0.1f0 || error("Final hold inconsistent with pose or reward")
        end
        (scratch=encode_frame_data(r,a), lerobot=encode_frame_data(ref,b))
    end
    write_comparison(pairs,history,out)
end

function write_comparison(pairs,history,out; recovery=false)
    scene = ZipArchives.ZipReader(read(joinpath(RESULTS,"scene.zip")))
    data = (;pairs,training=history,recovery,
            scene=JSON3.read(String(ZipArchives.zip_readentry(scene,"scene.json"))))
    # Reuse the exact FK check, WebGL renderer and wireframe fallback of the
    # original viewer. Only the generated file needs to travel to the browser.
    viewer = read(joinpath(@__DIR__,"report.html"),String)
    common = match(r"(?ms)^function decode\(.*?(?=^const statusNames=)",viewer)
    isnothing(common) && error("Cannot locate the shared renderer in scripts/report.html")
    template = read(joinpath(@__DIR__,"handoff.html"),String)
    html = replace(template, "__RENDERER__" => common.match,
                   "__TRAJECTORIES__" => replace(JSON3.write(data),"<"=>"\\u003c"))
    path = joinpath(mkpath(out),recovery ? "Recovery.html" : "Handoff.html")
    write(path,html)
    path
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(isempty(ARGS) ? handoff_report(joinpath(RESULTS,"handoff"),joinpath(@__DIR__,"..","runs")) :
            handoff_report(only(ARGS)))
end
