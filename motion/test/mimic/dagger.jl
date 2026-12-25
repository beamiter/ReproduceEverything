mutable struct DaggerFixture
    task::S.GenCoordTask
    x::Vector{Float32}
    targets::Vector{Vector{Float32}}
    step::Int
    mode::Symbol
end
S.state(env::DaggerFixture) = copy(env.x)
function S.reset!(env::DaggerFixture,x::AbstractVector)
    env.x .= x
    env.step = 0
    return S.state(env)
end
function S.step!(env::DaggerFixture,target)
    env.step += 1
    push!(env.targets,copy(target))
    env.mode === :error && error("unexpected simulator exception")
    env.mode === :unstable && throw(S.UnstableSimulation(0.0))
    # The student observes a position displaced from its reference.
    env.x[8:9] .= target .+ 0.2f0
    env.mode === :fall && env.step == 2 && (env.x[3] = 0)
    return S.state(env)
end

@testset "DAgger relabels only visited states and retains all earlier rounds" begin
    task = S.GenCoordTask(2;action_scale=Float32[0.5,0.25])
    function motion(n,direction)
        c = zeros(Float32,17,n)
        c[3:4,:] .= 1
        c[8,:] .= direction .* range(0.1f0,0.5f0;length=n)
        return c
    end
    lib = S.MotionLibrary([motion(9,1),motion(4,-1)])
    original = deepcopy(lib.clips)
    plant(mode) = DaggerFixture(task,zeros(Float32,17),Vector{Float32}[],0,mode)
    function actor(n)
        cfg = S.TrainingConfig(actor_hidden=(8,),latent_dim=3,goal_frames=n,goal_stride=n,
            wm_hidden=(8,),critic_hidden=(8,),replay_capacity=16)
        p = S.Trainer(task,lib;config=cfg,rng=MersenneTwister(31+n)).policy
        if n == 1
            layer = last(values(p.parameters.decoder))
            fill!(layer.weight,0)
            fill!(layer.bias,0)
        end
        return M.Policy(p,M.Residual(task.neutral_position,task.action_scale),:distilled)
    end
    student, teachers = actor(1),(actor(2),actor(3))
    snapshot = deepcopy((student.base.parameters,map(p->p.base.parameters,teachers)))
    env = plant(:fall)
    runs = [M._dagger_rollout(env,student,lib,i) for i in 1:2]
    @test all(r -> r.score.failed && r.score.steps == r.score.samples == 2,runs)
    @test env.targets[1] ≈ lib.clips[1][8:9,2]
    @test runs[1].states[8:9,2] ≈ env.targets[1] .+ 0.2f0
    @test runs[2].states[:,1] == lib.clips[2][:,1]
    @test runs[1].score.normalized_return == M.evaluate!(env,student,lib).normalized_return
    fresh = M._distill_labels(task,lib.clips,teachers,[r.states for r in runs],student.base,[2,2])
    # At the last visited state the teacher still sees frame 5, after the fall.
    refs = reshape(lib.clips[1][:,[3,5]],17,1,2)
    teacher(x) = vec(S.processed_action(task,M.policy_action(teachers[1],task,x,refs)))
    @test fresh.targets[:,2] ≈ teacher(runs[1].states[:,2:2])
    @test !isapprox(fresh.targets[:,2],teacher(lib.clips[1][:,2:2]))
    @test fresh.goal[1,2] == lib.clips[1][8,3]
    base = M._distill_data(task,lib,teachers,lib.clips,student.base)
    combined = M._dagger_append(base,fresh)
    @test combined.targets == hcat(base.targets,fresh.targets)
    @test combined.ranges == [[1:8;12:13],[9:11;14:15]]
    @test sum(combined.weights[:,combined.ranges[1]]) ≈ sum(combined.weights[:,combined.ranges[2]])
    kwargs = (;rounds=2,epochs=4,batch_size=6,learning_rate=0.003f0)
    train() = M.dagger_policy(plant(:fall),student,lib,teachers;kwargs...)
    result = train()
    @test result.policy.method === :dagger
    @test result.before == M.distillation_error(student,task,lib,teachers)
    @test result.after == M.distillation_error(result.policy,task,lib,teachers)
    @test result.policy.base.parameters != student.base.parameters
    @test result.policy.base.sensor_moments.count == student.base.sensor_moments.count
    @test result.history[1].aggregate_before.samples == [10,5]
    @test result.history[2].aggregate_after.samples == [12,7]
    @test result.history[1].visited_before == M._distill_metrics(student,task,fresh)
    @test all(h -> length(h.losses)==4 && all(isfinite,h.losses),result.history)
    @test train().history == result.history
    @test snapshot == (student.base.parameters,map(p->p.base.parameters,teachers))
    @test lib.clips == original
    unstable = M.dagger_policy(plant(:unstable),student,lib,teachers;rounds=1,epochs=1)
    first_round = only(unstable.history)
    @test all(r -> r.unstable && r.failed && r.steps==0 && r.samples==1,first_round.rollouts)
    @test first_round.aggregate_before.samples == [9,4]
    @test_throws ErrorException M.dagger_policy(plant(:error),student,lib,teachers)
    mktempdir() do dir
        saved = M.load_policy(M.save_policy(joinpath(dir,"dagger.jls"),result.policy))
        @test M.evaluate_library!(plant(:full),saved,lib) == M.evaluate_library!(plant(:full),result.policy,lib)
    end
    bad = plant(:full)
    @test_throws ArgumentError M.dagger_policy(bad,student,lib,teachers;rounds=0)
    @test_throws ArgumentError M.dagger_policy(bad,student,lib,teachers;epochs=-1)
    @test_throws ArgumentError M.dagger_policy(bad,student,lib,teachers;learning_rate=Inf)
    @test_throws ArgumentError M.dagger_policy(bad,student,lib,teachers;batch_size=0)
    @test_throws DimensionMismatch M.dagger_policy(bad,student,lib,teachers[1:1])
    @test isempty(bad.targets)
end
