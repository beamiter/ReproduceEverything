module SelectionCLI
include("../../scripts/mimic.jl")
end

@testset "Full-clip selection options" begin
    parse_args = SelectionCLI.tracking_options
    legacy = ["instanttrack","g1.xml","60","3","out","a.npz"]
    defaults = parse_args(legacy)
    @test defaults.argv == legacy && isnothing(defaults.every) && !defaults.balance_clips
    opts = parse_args(vcat(["--smoke","--balance-clips","--select-every","2",
                            "--validation","b.npz","--validation","c.npz"],legacy))
    @test opts.argv == legacy && opts.every == 2 && opts.balance_clips
    @test opts.validation == ["b.npz","c.npz"]
    for bad in (["--unknown"],["--select-every","0"],["--select-every","-1"],
                ["--select-every","2","--select-every","3"],["--validation","a.npz"],
                ["--validation"],["--validation","--smoke"])
        @test_throws ErrorException parse_args(bad)
    end
    mktempdir() do dir
        clip = touch(joinpath(dir,"train.npz"))
        # Alias via an alternate path must fail before loading any model.
        args = ["--select-every","2","--validation",joinpath(dir,".","train.npz"),
                "instanttrack","g1.xml","60","3",joinpath(dir,"out"),clip]
        @test_throws "distinct --validation" SelectionCLI.main(args)
        @test !ispath(joinpath(dir,"out"))
    end
end

@testset "Equal clip scores include early falls and failures on the last step" begin
    task = S.GenCoordTask(2)
    a = zeros(Float32,17,3)
    a[3:4,:] .= 1
    b = repeat(a,1,3)
    b[3,2:end] .= 0
    cfg = S.TrainingConfig(actor_hidden=(8,),wm_hidden=(8,),critic_hidden=(8,),
        latent_dim=4,goal_frames=2,goal_stride=1,replay_capacity=64)
    env() = Spring(task,copy(a[:,1]))
    lib = S.MotionLibrary([a,b])
    tracker = M.Tracker(M.InstantTrack(),[env()],lib;config=cfg)
    p = M.deploy(tracker)
    score = M.evaluate_library!(env(),p,lib)
    left, right = score.evaluations
    @test left.steps == 2 && !left.failed
    @test right.steps == 1 && right.failed
    @test score.completed == 1
    @test score.mean_completion == (1 + 1/8)/2
    @test score.mean_return ≈ (left.normalized_return + right.normalized_return)/2
    @test score.worst_return == min(left.normalized_return,right.normalized_return)
    @test !M._prefer_candidate(score,score)
    @test M._prefer_candidate(score,merge(score,(completed=0,mean_return=1.0)))
    @test M._prefer_candidate(score,merge(score,(mean_return=score.mean_return-0.1,)))
    @test M._prefer_candidate(score,merge(score,(worst_return=score.worst_return-0.1,)))
    @test M._prefer_candidate(score,merge(score,(mean_completion=0.5,)))
    short = M.evaluate_library!(env(),p,S.MotionLibrary([b[:,1:2]]))
    @test short.mean_completion == 1 && short.completed == 0
    @test_throws ArgumentError M._prefer_candidate(score,short)
    @test tracker.iteration == 0 && tracker.core.replay.count == 0
end
