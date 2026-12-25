import Lux, JSON3

mutable struct ProfileEnv
    task::S.GenCoordTask
    x::Vector{Float32}
    targets::Vector{Vector{Float32}}
    resets::Int
    fall_at::Int
    unstable_at::Int
end

function S.reset!(env::ProfileEnv, x::AbstractVector)
    env.x .= x
    empty!(env.targets)
    env.resets += 1
    return copy(env.x)
end

function S.step!(env::ProfileEnv, target::AbstractVector)
    step = length(env.targets)+1
    step == env.unstable_at && throw(S.UnstableSimulation((step-1)*env.task.dt))
    push!(env.targets,copy(target))
    # Under a 45° roll these world vectors give body velocities
    # (3,4,0) and (0,0,0.5), with the body still above the tilt limit.
    env.x[4:7] .= Float32[cospi(1/8),sinpi(1/8),0,0]
    n = env.task.joints
    c = sqrt(0.5f0)
    env.x[n+8:n+13] .= Float32[3,4c,4c,0,-0.5c,0.5c]
    step == env.fall_at && (env.x[3] = 0)
    return copy(env.x)
end

@testset "XSoma continuous command tracking and body-frame errors" begin
    tree = S.DifferentiableSkeleton(; parents=vcat(0,ones(Int,29)),
        body_positions=zeros(Float32,3,30), body_quaternions=repeat(Float32[1,0,0,0],1,30),
        joint_bodies=collect(2:30), joint_positions=zeros(Float32,3,29),
        joint_axes=repeat(Float32[0,1,0],1,29), tracked_bodies=collect(1:15))
    task = S.GenCoordTask(29;skeleton=tree,dt=0.25f0)
    @testset "Pelvis height, tilt and differentiable failure margins" begin
        ground = XSoma.Terrain(Float32[0 0.1; 0 0];origin=(0,0),width=0.5)
        x = repeat(XSoma.initial_state(task,ground,0.25f0,0.25f0),1,7)
        x[2,2:4] .= 0.75f0
        x[3,1:4] .= Float32[0.5,0.5,0.51,0.49]
        for (i,angle) in enumerate((59,60,61))
            x[4:5,4+i] .= (cospi(angle/360),sinpi(angle/360))
        end
        geo = XSoma.geometry(task,ground,x)
        @test size(geo.contact_margin) == size(geo.done) == (1,7)
        @test all(>(0),geo.contact_margin)
        @test vec(geo.pelvis_clearance)[1:4] ≈ Float32[0.5,0.4,0.41,0.39]
        @test geo.up_dot[6] ≈ 0.5f0
        @test geo.done == Float32[0 1 0 1 0 1 1]
        grad = only(Zygote.gradient(z -> sum(XSoma.geometry(task,ground,z).done),x))
        @test all(isfinite,grad)
        @test grad[3,2] ≈ -5f0
        @test grad[5,6] ≈ 7.5f0 atol=1e-4
    end
    env = ProfileEnv(task,zeros(Float32,71),Vector{Float32}[],0,0,0)
    terrain = XSoma.Terrain(zeros(Float32,2,2))
    model = S.mimic_mlp(100,(),29)
    params,state = Lux.setup(MersenneTwister(8),model)
    head = only(values(params))
    fill!(head.weight,0f0)
    fill!(head.bias,0f0)
    # Read previous action, gait phase cosine, forward speed and yaw command.
    head.weight[1,1] = head.weight[2,36] = head.weight[3,34] = head.weight[4,33] = 1
    head.bias[1] = 1
    policy = XSoma.Policy(model,params,state)
    profile = [(steps=1,velocity=(0,0,0)), (steps=2,velocity=(3,3,1.5))]
    run(p;kwargs...) = XSoma.evaluate_profile!(env,terrain,policy,p;kwargs...)
    result = run(profile;origin=(0.25,-0.5))
    @test env.resets == 1 && env.x[1:2] == [0.25,-0.5]
    @test result.steps == result.requested == 3 && !result.failed
    @test result.status == :completed
    @test [t[1] for t in env.targets] == [0.25,0.5,0.75]
    @test [t[2] for t in env.targets] ≈ [-0.25,0,-0.25] atol=1e-6
    @test [t[3] for t in env.targets] == [0,0.75,0.75]
    @test [t[4] for t in env.targets] == [0,0.375,0.375]
    @test [s.mean_velocity_error for s in result.segments] ≈ [5,1] atol=1e-5
    @test [s.mean_yaw_rate_error for s in result.segments] ≈ [0.5,1] atol=1e-5
    @test result.mean_velocity_error ≈ 7/3 atol=1e-5
    @test result.mean_yaw_rate_error ≈ 5/6 atol=1e-5

    single = XSoma.evaluate!(env,terrain,policy;steps=1,velocity=zeros(3))
    @test keys(single) == (:steps,:requested,:failed,:velocity,:origin,:mean_velocity_error)
    @test single.mean_velocity_error == result.segments[1].mean_velocity_error
    saved = env.resets
    for bad in ((), ((steps=0,velocity=(0,0,0)),),
                (profile[1],(steps=2,velocity=(1,NaN,0))),
                (profile[1],(steps=typemax(Int),velocity=(0,0,0))),
                ((steps=true,velocity=(0,0,0)),), ((steps=2,velocity=(0,0)),),
                ((steps=2,velocity=(1e300,0,0)),), ((duration=1,velocity=(0,0,0)),))
        @test_throws ArgumentError run(bad)
    end
    @test_throws ArgumentError run(profile; origin=(0,Inf))
    @test env.resets == saved

    push!(profile,(steps=4,velocity=(0,0,0)))
    env.fall_at = 2
    fall = run(profile)
    @test fall.failed && fall.status == :fall
    @test fall.steps == 2 && fall.requested == 7
    @test fall.mean_velocity_error ≈ 3 atol=1e-5
    @test fall.mean_yaw_rate_error ≈ 0.75 atol=1e-5
    @test [s.steps for s in fall.segments] == [1,1,0]
    @test [s.status for s in fall.segments] == [:completed,:fall,:unreached]
    @test isnothing(fall.segments[3].mean_velocity_error)

    env.fall_at = 0
    env.unstable_at = 2
    unstable = run(profile)
    @test unstable.failed && unstable.status == :unstable && unstable.steps == 1
    @test [s.status for s in unstable.segments] == [:completed,:unstable,:unreached]
    @test unstable.mean_velocity_error == result.segments[1].mean_velocity_error
    @test unstable.segments[2].steps == 0 && isnothing(unstable.segments[2].mean_yaw_rate_error)
    env.unstable_at = 1
    empty_trial = run(profile)
    @test empty_trial.steps == 0 && empty_trial.requested == 7
    @test isnothing(empty_trial.mean_velocity_error) && isnothing(empty_trial.mean_yaw_rate_error)
    @test JSON3.read(JSON3.write(empty_trial)).segments[1].status == "unstable"
end
