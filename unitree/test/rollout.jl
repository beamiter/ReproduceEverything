@testset "PD schedule, guidance and replay" begin
    root = ENV["UNITREE_ROOT"]
    cfg = U.config(:g1)
    sim = U.Simulator(root,:g1)
    try
        c = U.Controller(:g1)
        @test_throws ArgumentError U.step!(sim,U.Controller(:h1_2))
        @test_throws ArgumentError U.step!(sim,c,(0.,0.,Inf))
        @test_throws DimensionMismatch U.step!(sim,c,(0.,0.))
        @test U.sim_time(sim) == 0
        frame = U.step!(sim,c)
        @test c.counter == 10
        @test frame.qpos == U.sim_state(sim).qpos
        @test c.observation[1:3] == Float32.(0.25frame.qvel[4:6])
        @test c.action[1:3] ≈ [0.2597762,0.17646809,-0.01166431] atol=1e-5
        U.reset!(sim)
        @test_throws ArgumentError U.step!(sim,c)
        @test_throws ArgumentError U.rollout(sim,c;ticks=0)
        @test_throws ArgumentError U.rollout(sim,c;heading_gain=-1.)
        @test_throws ArgumentError U.rollout(sim,c;lookahead=1.)
        @test_throws ArgumentError U.rollout(sim,c;heading_gain=1.,lookahead=1.,command=(0.,.2,0.))
        run() = U.rollout(sim,c;ticks=50,command=t -> t<=20 ? (0.,0.,0.) : (.5,0.,0.))
        first = run()
        @test first == run()
        @test first.seconds ≈ 1.0 && first.physics_steps == 500
        @test c.observation[7:9] == Float32[1,0,0]
        # Verify that guidance uses the post-PD pose of the same frame.
        errors = Float64[]
        function capture(t,state,ctrl)
            q = state.qpos
            expected = clamp(atan(-q[2],1.)-U._yaw(q),-0.5,0.5)
            push!(errors,abs(ctrl.observation[9]/0.25-expected))
        end
        U.rollout(sim,c;ticks=100,heading_gain=1.,lookahead=1.,sample=capture)
        @test maximum(errors) < 1e-7
    finally
        close(sim)
    end
    segments = JSON3.read(read(joinpath(@__DIR__,"..","examples","commands.json"),String))
    @test_throws ArgumentError UnitreePlay.play(root,:g1,[])
    @test_throws ArgumentError UnitreePlay.play(root,:g1,[(ticks=0,command=(0,0,0))])
    for robot in U.ROBOTS
        replay = UnitreePlay.play(root,robot,segments)
        @test replay.result.physics_steps == 1600
        @test [x.tick for x in replay.boundaries] == [40,80,120,160]
        @test replay.result.peak_tilt_deg < 25
    end
end

@testset "Three robots, 60 seconds each, three guidance settings" begin
    mktempdir() do dir
        paths = joinpath(dir,"paths.json")
        evaluation = UnitreeEvaluate.evaluate(ENV["UNITREE_ROOT"];path_output=paths)
        data = JSON3.read(read(paths,String))
        @test length(evaluation.robots) == length(data.robots) == 3
        for (r,trace) in zip(evaluation.robots,data.robots)
            @test string(r.robot) == trace.robot
            @test length(trace.raw) == length(trace.feedback) == 61
            @test trace.raw[end] == r.official.finish[1:2]
            @test trace.feedback[end] == r.guided.finish[1:2]
            @test [p.tick for p in r.checkpoints] == [1,10,100,500,3000]
            # A long independent rollout can drift even with close single-frame inference.
            @test maximum(x.position_error for x in r.checkpoints[1:3]) < 0.005
            @test r.checkpoints[1].max_action_error < 5e-5
            for result in (r.official,r.yaw_only,r.guided)
                @test result.ticks == 3000 && result.physics_steps == 30000
                @test result.seconds ≈ 60.
                @test result.min_z > 0.7 && result.peak_tilt_deg < 20
                @test result.distance > 20
            end
            @test r.guided.max_lateral < 0.5
            @test r.guided.max_lateral < r.official.max_lateral
            @test r.guided.displacement[1] > 20
        end
        svg = UnitreePaths.render(data)
        @test startswith(svg,"<svg") && endswith(strip(svg),"</svg>")
    end
end
