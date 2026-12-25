@testset "Adaptive full-clip training resets" begin
    task = S.GenCoordTask(2;dt=0.5f0)
    easy = zeros(Float32,17,6)
    easy[3:4,:] .= 1
    hard = copy(easy)
    hard[3,end] = 0  # Fail on the final target, with all five steps observed.
    lib = S.MotionLibrary([easy,hard])
    env() = Spring(task,copy(easy[:,1]))
    config = S.TrainingConfig(wm_hidden=(8,8),actor_hidden=(8,8),critic_hidden=(8,),
        goal_frames=2,goal_stride=1,latent_dim=4,replay_capacity=128)
    unbalanced = M.Tracker(M.InstantTrack(),[env()],lib;config)
    @test_throws ArgumentError M.refresh_curriculum!(unbalanced,env())
    tracker = M.Tracker(M.BlinkMimic(balance_clips=true,probe_share=1f0),
        [env() for _ in 1:64],lib;config,rng=MersenneTwister(121))
    decoder = last(values(tracker.averaged.base.parameters.decoder))
    fill!(decoder.weight,0f0)
    fill!(decoder.bias,0f0)
    c, b = tracker.collector, tracker.bins
    @test_throws ArgumentError M.refresh_curriculum!(tracker,first(c.envs))
    for bad in (0, -0.1, 1.01, true, Inf, NaN)
        @test_throws ArgumentError M.refresh_curriculum!(tracker,env();uniform_share=bad)
    end
    @test isempty(b.clip_weights)
    b.probes[end] = 3
    initial = M.probabilities(b,1f0;balance_clips=true)
    stream = (copy(c.clip),copy(c.frame),S.state.(c.envs))
    rng = copy(tracker.core.rng)
    probe_rng = copy(tracker.probe_rng)
    report = M.refresh_curriculum!(tracker,env();uniform_share=0.2)
    @test stream == (c.clip,c.frame,S.state.(c.envs))
    @test tracker.core.rng == rng && tracker.probe_rng == probe_rng
    @test tracker.core.replay.count == tracker.iteration == 0
    left,right = report.evaluations
    @test left.normalized_return == 1 && !left.failed
    @test right.steps == right.requested == 5 && right.failed
    @test report.difficulty ≈ [0,2-Float64(right.normalized_return)]
    @test report.probabilities ≈ [0.1,0.9]
    # Conditional probabilities must not change when clip weights change.
    actual = M.probabilities(b,1f0;balance_clips=true)
    @test actual ≈ initial .* [0.2,0.2,0.2,1.8,1.8,1.8]
    @test actual[4:6] ≈ [0,0,0.9]
    @test M._curriculum_weights([1.,0.25,0.],0.3) ≈ [0.66,0.24,0.1]
    report.probabilities[1] = 1  # A caller cannot overwrite the live weights.
    @test b.clip_weights ≈ [0.1,0.9]
    c.max_episode_steps = 1
    info = M.collect!(tracker,1)
    @test sum(info.clip_resets) == info.episodes == length(c.envs)
    @test info.clip_resets == [count(==(i),c.clip) for i in 1:2]
    @test info.clip_resets[2] > 44 && all(==(6),c.frame[c.clip .== 2])
    @test M.refresh_curriculum!(tracker,env();uniform_share=1).probabilities == [0.5,0.5]
    lib.clips[2][3,end] = 1
    perfect = M.refresh_curriculum!(tracker,env())
    @test perfect.difficulty == [0,0] && perfect.probabilities == [0.5,0.5]
end

@testset "Adaptive and validation schedules are independent" begin
    parse_args = SelectionCLI.tracking_options
    args = ["xmimic","g1.xml","60","4","out","a.npz","b.npz"]
    @test isnothing(parse_args(args).adapt_every)
    opts = parse_args(vcat(["--adapt-every","2","--uniform-share","0.4",
                            "--select-every","3","--validation","holdout.npz"],args))
    @test opts.argv == args && opts.balance_clips
    @test opts.adapt_every == 2 && opts.uniform_share == 0.4
    @test opts.every == 3 && opts.validation == ["holdout.npz"]
    @test parse_args(["--adapt-every","2"]).uniform_share == 0.2
    for bad in (["--adapt-every"],["--adapt-every","0"],["--uniform-share","0.2"],
                ["--adapt-every","1","--adapt-every","2"],
                ["--adapt-every","1","--uniform-share","0"],
                ["--adapt-every","1","--uniform-share","Inf"],
                ["--adapt-every","1","--uniform-share","NaN"],
                ["--adapt-every","1","--uniform-share","1","--uniform-share","1"])
        @test_throws ErrorException parse_args(bad)
    end
end
