include("../../scripts/nabla_trace.jl")

# Replay specified measurements so each termination boundary can be tested
# independently of controller training and of the contact solver.
mutable struct TraceFixture
    task::SM.GenCoordTask
    joint_names::Vector{String}
    states::Matrix{Float32}
    frame::Int
    unstable::Int
end
SM.state(e::TraceFixture) = e.states[:,e.frame]
SM.simulation_time(e::TraceFixture) = (e.frame-1)*Float64(e.task.dt)
function SM.reset!(e::TraceFixture,x)
    e.frame = 1
    e.states[:,1] .= x
    return SM.state(e)
end
function SM.step!(e::TraceFixture,target)
    e.frame == e.unstable && throw(SM.UnstableSimulation(SM.simulation_time(e)))
    e.frame += 1
    return SM.state(e)
end

@testset "Nabla trace CLI and output protection" begin
    mktempdir() do dir
        args = [touch(joinpath(dir,"g1.xml")),joinpath(dir,"run.json"),
                touch(joinpath(dir,"policy.jls")),touch(joinpath(dir,"clip.npz"))]
        @test NablaTrace.options(args).engine == "native"
        opts = NablaTrace.options(["--engine","mujoco","--fps","50",args...])
        @test opts.engine == "mujoco" && opts.fps == 50
        for bad in (["--fps","0"],["--engine","other"],["--engine"],
                    ["--fps","60","--fps","60"],["--model-order"])
            @test_throws ErrorException NablaTrace.options([args;bad])
        end
        touch(args[2])
        @test_throws "fresh output" NablaTrace.options(args)
    end
end

@testset "Nabla trace alignment, support geometry and first failure" begin
    tree = SM.DifferentiableSkeleton(parents=[0,1,1], joint_bodies=[2,3],
        body_positions=[0 0.125 0.125; 0 0.25 -0.25; 0 -0.75 -0.75],
        body_quaternions=[1 1 1; 0 0 0; 0 0 0; 0 0 0],
        joint_positions=zeros(3,2),joint_axes=[0 0; 1 1; 0 0])
    task = SM.GenCoordTask(2;skeleton=tree)
    names = ["left_ankle_roll_joint","right_ankle_roll_joint"]
    model = NE.Model(task; mass=[2.,1.,1.], inertia=repeat(Matrix{Float64}(I,3,3),1,1,3),
        joint_names=names, contacts=[NE.ContactPoint(2,zeros(3);radius=0.125)])
    clip = zeros(Float32,17,5)
    clip[3:4,:] .= 1
    clip[8,2:end] .= 0.125
    clip[9,2:end] .= -0.25
    library = SM.MotionLibrary([clip])
    cfg = SM.TrainingConfig(actor_hidden=(8,),wm_hidden=(8,),critic_hidden=(8,),
        latent_dim=3,goal_frames=2,goal_stride=1,replay_capacity=32)
    base = SM.Trainer(task,library;config=cfg,rng=MersenneTwister(46)).policy
    decoder = last(values(base.parameters.decoder))
    fill!(decoder.weight,0)
    fill!(decoder.bias,0)
    policy = Mimic.Policy(base,Mimic.Residual(task.neutral_position,task.action_scale),:nablamimic)
    samples = copy(clip)
    samples[10,2] = 0.5f0
    samples[13:15,3] .= (3,4,0)
    samples[8,3] += 0.125f0
    env = TraceFixture(task,names,samples,1,0)
    record() = NablaTrace.trace!(env,model,policy,library)
    full = record()
    @test full.evaluation_matches && full.evaluation == Mimic.evaluate!(env,policy,library)
    @test full.stop.reason == :completed && !full.evaluation.failed
    @test [t.frame for t in full.trace] == 2:5
    @test [t.step for t in full.trace] == 1:4
    @test full.initial.com_m ≈ [0.0625,0,0.625]
    @test full.initial.com_from_ankles_xy_m ≈ [-0.0625,0]
    @test full.initial.left_foot_gap_m == 0.125 && isnothing(full.initial.right_foot_gap_m)
    @test full.trace[1].com_velocity_m_s ≈ [0.5,0,0]
    @test (full.trace[1].action_min,full.trace[1].action_max) == (-1,0.5)
    @test (full.trace[1].target_min_rad,full.trace[1].target_max_rad) == (-0.25,0.125)
    @test full.trace[2].angular_speed_rad_s == 5
    @test full.trace[2].joint_rmse_rad ≈ 0.125/sqrt(2)

    # The reference may itself be tilted. Only the projected up error
    # determines termination, not the absolute angle of the measured pose.
    samples[4:7,5] .= (0,1,0,0)
    @test record().stop.reason == :tilt
    library.clips[1][4:7,5] .= (0,1,0,0)
    @test record().stop.reason == :completed
    samples[3,3] = 0.75f0
    failure = record()
    @test failure.stop.reason == :height && failure.evaluation.failed
    @test failure.evaluation.steps == 2 && failure.evaluation.requested == 4
    @test failure.trace[2].normalized_return == failure.evaluation.normalized_return ==
        sum(r.reward for r in failure.trace)/(5f0 * task.dt * 4)
    samples[4:7,3] .= (0,1,0,0)
    @test record().stop.reason == :height_and_tilt
    env.unstable = 2
    discarded = record()
    @test discarded.stop.reason == :unstable && discarded.stop.step == 2
    @test length(discarded.trace) == discarded.evaluation.steps == 1
    @test discarded.evaluation.failed && discarded.evaluation_matches
    env.unstable = 1
    @test isempty(record().trace) && iszero(record().evaluation.normalized_return)
end
