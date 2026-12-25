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
        @test_throws ArgumentError U.rollout(sim,c;position_gain=Inf)
        @test_throws ArgumentError U.rollout(sim,c;position_gain=-1.)
        @test_throws ArgumentError U.rollout(sim,c;heading_gain=1.,lookahead=1.,position_gain=1.)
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

        # Compare against a circle of radius two independently of the integrator.
        positions,headings = Float64[],Float64[]
        function measure(t,state,ctrl)
            θ = .25*(t-1)*.02
            q = state.qpos
            push!(positions,hypot(q[1]-2sin(θ),q[2]-2(1-cos(θ))))
            push!(headings,mod(θ-U._yaw(q)+π,2π)-π)
        end
        arc = U.rollout(sim,c;ticks=101,command=(.5,0.,.25),sample=measure,
                        heading_gain=1.,position_gain=1.)
        @test arc.reference_finish[3] ≈ 0.5
        @test arc.position_rmse ≈ norm(positions)/sqrt(101)
        @test arc.max_position_error ≈ maximum(positions)
        @test arc.end_position_error ≈ last(positions)
        @test arc.heading_rmse_rad ≈ norm(headings)/sqrt(101)

        warmup = U.rollout(sim,c;ticks=1)
        @test isnothing(warmup.applied_velocity_rmse)
        @test warmup.reference_finish == (0.,0.,0.)
        # Reuse mutable storage across the segment change; a rollout must
        # consume each command only once and remember its values by copy.
        seen,velocity = Int[],zeros(3)
        function next_command(t)
            push!(seen,t)
            velocity .= t == 1 ? (.5,-.1,0.) : (-.3,.2,1.)
            return velocity
        end
        measured = Float64[]
        function record_velocity(t,state,ctrl)
            t == 2 || return
            sn,cs = sincos(U._yaw(state.qpos))
            vx,vy = state.qvel[1:2]
            append!(measured,(cs*vx+sn*vy,cs*vy-sn*vx))
        end
        split = U.rollout(sim,c;ticks=2,command=next_command,sample=record_velocity)
        @test seen == [1,2]
        @test collect(split.reference_finish) ≈ [.01,-.002,0.]
        @test split.applied_velocity_rmse ≈ norm(measured-[.5,-.1])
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

@testset "Timed figure-eight tracking with released policies" begin
    segments = JSON3.read(read(joinpath(@__DIR__,"..","examples","turns.json"),String))
    report = UnitreePlay.compare(ENV["UNITREE_ROOT"],segments)
    @test report.sample_seconds ≈ collect(0.:.5:40.)
    @test length(report.reference_path) == 81
    @test norm(collect(last(report.reference_path))) < 1e-10
    @test map(r -> r.robot,report.robots) == U.ROBOTS
    for r in report.robots
        for run in (r.raw,r.heading,r.tracked)
            @test run.physics_steps == 20010
            @test run.seconds ≈ 40.02
            @test run.min_z > .7 && run.peak_tilt_deg < 20.
            @test run.reference_finish[1:2] == last(report.reference_path)
            @test length(run.path) == length(report.reference_path)
            @test last(run.path) == Tuple(run.finish[1:2])
            @test run.position_rmse <= run.max_position_error
            @test 0 <= run.applied_velocity_rmse < .5
        end
        @test r.tracked.position_rmse < .2
        @test r.tracked.position_rmse < r.heading.position_rmse < r.raw.position_rmse
        @test r.tracked.max_position_error < .4
    end
end
