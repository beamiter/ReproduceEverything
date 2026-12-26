using PushT
import JSON3

function main()
    data = demonstrations()
    episodes = [replay(data, i) for i in eachindex(data.ends)]
    summary = (; episodes=length(episodes), frames=sum(r.frames for r in episodes),
        success=count(r -> r.best > 0.95, episodes),
        final_success=count(r -> r.final > 0.95, episodes),
        max_initial_error=maximum(r.initial_error for r in episodes),
        max_position_error=maximum(r.position_error for r in episodes),
        max_angle_error=maximum(r.angle_error for r in episodes),
        max_keypoint_error=maximum(r.point_error for r in episodes),
        mean_best_score=sum(min(1.,r.best/0.95) for r in episodes) / length(episodes))
    dir = isempty(ARGS) ? joinpath(@__DIR__, "..", "runs") : only(ARGS)
    mkpath(dir)
    JSON3.write(joinpath(dir, "replay.json"), (; summary, episodes))
    println(summary)
end
main()
