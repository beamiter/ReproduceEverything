@testset "Residual distillation across teachers and motion lengths" begin
    task = S.GenCoordTask(2; neutral_position=Float32[0.05,-0.1], action_scale=Float32[0.5,0.25])
    function trajectory(n,sign)
        clip = zeros(Float32,S.state_dim(task),n)
        clip[3:4,:] .= 1
        clip[8,:] .= sign .* range(0.1f0,0.25f0;length=n)
        clip[9,:] .= -0.1f0
        return clip
    end
    library = S.MotionLibrary([trajectory(9,1),trajectory(4,-1)])
    states = deepcopy(library.clips)
    states[2][8,:] .+= 0.02f0
    saved = deepcopy(states)
    function teacher(id,bias)
        cfg = S.TrainingConfig(actor_hidden=(8,8),latent_dim=4,goal_frames=id,goal_stride=id,
            wm_hidden=(8,),critic_hidden=(8,),replay_capacity=16)
        p = S.Trainer(task,library; config=cfg,rng=MersenneTwister(7+id)).policy
        layer = last(values(p.parameters.decoder))
        fill!(layer.weight,0f0)
        layer.bias .= bias
        return M.Policy(p,M.Residual(task.neutral_position,task.action_scale),
                        (:blinkmimic,:nablamimic)[id])
    end
    teachers = (teacher(1,Float32[0.25,0]),teacher(2,Float32[0,-1]))
    baseline = teacher(2,zeros(Float32,2))
    params = deepcopy(map(p->p.base.parameters,teachers))
    before = M.distillation_error(baseline,task,library,teachers;states)
    @test before.samples == [8,3]
    @test before.per_clip ≈ [0.125,0.25] ./ sqrt(2) atol=1e-7
    @test before.rmse ≈ sqrt((0.125^2+0.25^2)/4) atol=1e-7
    @test M.distillation_error(teachers[1],task,library,fill(teachers[1],2)).rmse == 0
    cfg = S.TrainingConfig(actor_hidden=(8,),latent_dim=3,goal_frames=3,goal_stride=2,learning_rate=0.01f0)
    data = M._distill_data(task,library,teachers,states,cfg)
    @test sum(data.weights[:,1:8]) ≈ sum(data.weights[:,9:11])
    @test data.sensor[:,9:11] == S.state_features(task,states[2][:,1:3])
    @test data.goal[1:4:9,9] == library.clips[2][8,[2,4,4]]
    @test data.targets[:,11] ≈ library.clips[2][8:9,end] .- [0,0.25]
    train() = M.distill_policy(task,library,teachers; states,config=cfg,epochs=40,
                                batch_size=7,rng=MersenneTwister(174))
    fit = train()
    @test length(fit.losses) == 40 && all(isfinite,fit.losses)
    @test fit.after.rmse < fit.before.rmse / 2
    @test fit.after == M.distillation_error(fit.policy,task,library,teachers;states)
    @test fit.policy.base.sensor_moments.count == 11
    @test fit.policy.base.goal_moments.count == 11
    @test fit.policy.base.goal_frames == 3 && fit.policy.base.goal_stride == 2
    @test fit.policy.method === :distilled
    @test train().losses == fit.losses
    @test map(p->p.base.parameters,teachers) == params
    @test all(p -> iszero(p.base.sensor_moments.count),teachers)
    @test states == saved
    mktempdir() do dir
        restored = M.load_policy(M.save_policy(joinpath(dir,"student.jls"),fit.policy))
        @test M.distillation_error(restored,task,library,teachers;states) == fit.after
    end
    @test_throws DimensionMismatch M.distill_policy(task,library,teachers[1:1])
    @test_throws DimensionMismatch M.distill_policy(task,library,teachers;states=reverse(states))
    @test_throws ArgumentError M.distill_policy(task,library,teachers;epochs=0)
    @test_throws ArgumentError M.distill_policy(task,library,teachers;batch_size=0)
    @test_throws ArgumentError M.distill_policy(task,library,(teachers[1],teachers[2].base))
    @test_throws ArgumentError M.distill_policy(S.GenCoordTask(2),library,teachers)
    states[1][8,1] = NaN32
    @test_throws ArgumentError M.distill_policy(task,library,teachers;states)
end
