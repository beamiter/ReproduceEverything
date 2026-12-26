# Draw paired displaced-cube rollouts using the same renderer as handoff_report.jl.
include("handoff_report.jl")

function recovery_report(dir,out)
    archive = ZipArchives.ZipReader(read(joinpath(dir,"trajectories.zip")))
    history = json(joinpath(RESULTS,"handoff","training.json"))
    rows = json(joinpath(dir,"evaluation.json"))
    !isempty(rows) && allunique(r.seed for r in rows) || error("Empty or duplicate evaluations")
    function load_episode(key,r)
        mat = read_track(archive,key,r)
        hit = findfirst(==(4),view(mat,38,:))
        r.steps==300 && r.first_success==(isnothing(hit) ? 0 : hit-1) ||
            error("Invalid completion time")
        0<=r.hold_steps<=300 && (r.hold_steps>=10)==r.left_hold || error("Invalid retention")
        mat
    end
    pairs = map(rows) do r
        r.policy_sha==history.policy_sha && r.seed==r.once.seed==r.reobserve.seed ||
            error("Mismatched policy or seed")
        r.after_step==30 && sort(abs.(r.offset))==[0.0,0.03] || error("Unexpected perturbation")
        a = load_episode("reobserve",r.reobserve)
        b = load_episode("once",r.once)
        a[:,1:31] == b[:,1:31] || error("Pre-displacement trajectories differ")
        (;offset=r.offset,reobserve=encode_frame_data(r.reobserve,a),once=encode_frame_data(r.once,b))
    end
    write_comparison(pairs,history,out;recovery=true)
end

if abspath(PROGRAM_FILE)==@__FILE__
    println(isempty(ARGS) ? recovery_report(joinpath(RESULTS,"recovery"),joinpath(@__DIR__,"..","runs")) :
        recovery_report(only(ARGS),only(ARGS)))
end
