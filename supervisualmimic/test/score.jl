module ScoreCLI
include("../scripts/score.jl")
end

@testset "Paired clock and commander scores" begin
    row = (steps=42,obstacles=1,crossed_all=true,crossed_all_on_feet=true,
           failed=true,finished=true,strayed=true,lost=false,recovered=true,
           on_course=0.75,reference_distance=0.6,heading_error=0.4,velocity_error=0.5)
    flat = (;row...,obstacles=0,crossed_all=false,crossed_all_on_feet=false,
            strayed=false,recovered=false,failed=false,reference_distance=0.1)
    stats = ScoreCLI.score_stats([row,flat])
    @test stats.clips == 2 && stats.steps == 84
    @test stats.clips_with_obstacles == stats.crossed_all == stats.crossed_all_on_feet == 1
    @test stats.failed == stats.recovered == 1 && stats.lost == 0
    @test stats.median_distance == 0.1
    track = (;row...,body_global_error=1.0,body_local_error=0.2,joint_error=0.3)
    @test ScoreCLI.score_stats([track]).mean_body_local_error == 0.2
    @test ScoreCLI.score_stats([track]).mean_joint_error == 0.3
    @test_throws ArgumentError ScoreCLI.score_stats([])
    pairs = [(iteration=i,clock=i,commander=i+1) for i in (10,2,8,4,6)]
    result = ScoreCLI.summarize_scores(pairs)
    @test result.final_over == [4,6,8,10]
    @test result.final == 7.5
    @test result.snapshots[1].mean == 2.5
    @test ScoreCLI.summarize_scores(pairs[1:1]).final == 10.5
    @test_throws ArgumentError ScoreCLI.summarize_scores(vcat(pairs,pairs))
    @test_throws ArgumentError ScoreCLI.score_run("php5","official","";variant=7)
    mktempdir() do folder
        @test_throws ArgumentError ScoreCLI.score_inputs(folder)
        for i in (10,2)
            dir = mkpath(joinpath(folder,"snapshots",string(i)))
            @test_throws ArgumentError ScoreCLI.score_inputs(folder)
            touch(joinpath(dir,"vision.jls"))
        end
        paths = ScoreCLI.score_inputs(folder)
        @test first.(paths) == [2,10]
        @test only(ScoreCLI.score_inputs(paths[1][2])) == (0,paths[1][2])
    end
end
