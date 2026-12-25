include("../../scripts/nabla_drift.jl")

@testset "Drift CLI accepts identical checkpoints and protects outputs" begin
    mktempdir() do dir
        xml = touch(joinpath(dir,"g1.xml"))
        out = joinpath(dir,"scores.json")
        checkpoint = touch(joinpath(dir,"policy.jls"))
        clip = touch(joinpath(dir,"reference.npz"))
        args = [xml,out,checkpoint,checkpoint,clip]
        @test NablaDrift.options(args).fps == 60
        @test NablaDrift.options(["--fps","50",args...]).fps == 50
        @test_throws "duplicate" NablaDrift.options([args;clip])
        @test_throws "positive" NablaDrift.options([args;"--fps";"0"])
        @test_throws "unknown" NablaDrift.options([args;"--model-order"])
        touch(out)
        @test_throws "fresh output" NablaDrift.options(args)
    end
end

@testset "Paired neural output drift on shared references" begin
    names = ["hip","knee"]
    task = SM.GenCoordTask(2; action_scale=[0.5,0.25])
    data = zeros(Float32,17,262)
    data[3:4,:] .= 1
    data[8,:] .= sin.(range(0f0,8f0;length=size(data,2)))
    library = SM.MotionLibrary([data])
    function policy(; width=8,stride=2)
        cfg = SM.TrainingConfig(actor_hidden=(width,),wm_hidden=(8,),critic_hidden=(8,),
            latent_dim=3,goal_frames=2,goal_stride=stride,replay_capacity=16,action_clip=0.75f0)
        base = SM.Trainer(task,library;config=cfg,rng=MersenneTwister(77)).policy
        return Mimic.Policy(base,Mimic.Residual(task.neutral_position,task.action_scale),:nablamimic)
    end
    a = policy()
    same = NablaDrift.check_pair(task,names,a,a)
    @test same.same_parameters && same.same_normalization
    @test_throws "different neural" NablaDrift.check_pair(task,names,a,policy(width=10))
    @test_throws "different goal" NablaDrift.check_pair(task,names,a,policy(stride=3))
    @test_throws "NablaMimic" NablaDrift.check_pair(task,names,a,Mimic.Policy(a.base,a.head,:xmimic))
    @test_throws ArgumentError NablaDrift.check_pair(SM.GenCoordTask(2),names,a,a)
    equal = NablaDrift.reference_stats(task,library,1,a,a)
    @test iszero(equal.energy[:,3])
    @test isnothing(NablaDrift.summarize(equal,names).largest_rms_joint)

    # Compare the batched windows to single-step inference including the
    # first frame, the batch boundary, and clamped lookahead at clip end.
    b = deepcopy(a)
    b.base.sensor_moments.average[11] = 0.45f0
    info = NablaDrift.check_pair(task,names,a,b)
    @test info.same_parameters && !info.same_normalization
    paired = NablaDrift.reference_stats(task,library,1,a,b)
    @test paired.steps == 261 && sum(paired.energy[:,3]) > 0
    expected = zeros(2,3)
    for t in 1:paired.steps
        refs = SM.motion_window(library.clips,(1,),(t+1,),2,2)
        raw(p) = vec(SM.policy_action(p.base,task,data[:,t:t],refs)) .* task.action_scale
        x,y = Float64.(raw(a)),Float64.(raw(b))
        expected .+= abs2.([x y y-x])
    end
    @test paired.energy ≈ expected rtol=1e-5

    # Fixed biases isolate radians, clipping and paired RMS. The neural
    # residual excludes the changing reference, even when the total clips.
    for (p,bias) in ((a,[0.5,-0.25]),(b,[-0.25,1.5]))
        layer = last(values(p.base.parameters.decoder))
        fill!(layer.weight,0)
        vec(layer.bias) .= bias
    end
    s = NablaDrift.summarize(NablaDrift.reference_stats(task,library,1,a,b),names;per_joint=true)
    @test s.initial.rms_rad ≈ hypot(0.25,0.0625)/sqrt(2)
    @test s.final.rms_rad ≈ hypot(0.125,0.1875)/sqrt(2)
    @test s.drift.rms_rad ≈ hypot(0.375,0.25)/sqrt(2)
    @test s.drift.max_abs_rad == 0.375
    @test s.largest_rms_joint == s.largest_peak_joint == "hip"
    @test [j.drift.rms_rad for j in s.joints] == [0.375,0.25]
    last(values(b.base.parameters.decoder)).bias[1] = Inf
    @test_throws "nonfinite" NablaDrift.check_pair(task,names,a,b)
end
