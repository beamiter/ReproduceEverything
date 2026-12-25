@testset "NablaMimic deployment options" begin
    args = ["nablamimic","robot.xml","60","3","out","example.npz"]
    defaults = NativeCLI.tracking_options(args)
    @test isnothing(defaults.policy_ema) && isnothing(defaults.save_every)
    @test Mimic.NablaMimic().decay === 0f0
    opts = NativeCLI.tracking_options([args;"--policy-ema";"0.95";"--save-every";"2"])
    @test opts.argv == args && opts.policy_ema === 0.95f0 && opts.save_every === 2
    @test NativeCLI.tracking_options([args;"--policy-ema";"0"]).policy_ema === 0f0
    for value in ("-0.1","1","NaN","Inf")
        @test_throws ErrorException NativeCLI.tracking_options([args;"--policy-ema";value])
    end
    for value in ("-1","0")
        @test_throws ErrorException NativeCLI.tracking_options([args;"--save-every";value])
    end
    for (flag,value) in (("--policy-ema","0.9"),("--save-every","1"))
        @test_throws ErrorException NativeCLI.tracking_options([args;flag])
        @test_throws ErrorException NativeCLI.tracking_options([args;flag;flag;value])
        @test_throws ErrorException NativeCLI.tracking_options([args;flag;value;flag;value])
        @test_throws "nablamimic" NativeCLI.main(["xmimic";args[2:end];flag;value])
    end
end

@testset "NablaMimic deployment averaging leaves training and adaptive resets unchanged" begin
    model = hinge_model(; decimation=2)
    clip = zeros(Float32,15,7)
    clip[3:4,:] .= 1
    clip[8,:] .= range(-0.05f0,0.05f0; length=7)
    library = SM.MotionLibrary([clip,reverse(clip; dims=2)])
    config = SM.TrainingConfig(wm_hidden=(8,),actor_hidden=(8,),critic_hidden=(8,),
        goal_frames=2,goal_stride=1,latent_dim=4,horizon=2,wm_steps=2,actor_batch=2,
        critic_epochs=1,critic_minibatches=1,replay_capacity=64)
    tracker(recipe) = Mimic.Tracker(recipe,[NE.Env(model)],library; config)
    decay = 0.75f0
    plain = tracker(Mimic.NablaMimic(; balance_clips=true))
    ema = tracker(Mimic.NablaMimic(; balance_clips=true, decay))
    envs = [NE.Env(model) for _ in 1:config.actor_batch]
    step(t) = Mimic.nabla_iteration!(t,envs; objective=:window,collect_steps=4)
    blend(x::NamedTuple,y::NamedTuple) = map(blend,x,y)
    blend(x,y) = decay .* x .+ (1f0-decay) .* y

    # Update one initializes the average. By update three, training would
    # diverge if collection or the curriculum used the averaged weights.
    previous = Mimic.deploy(ema)
    for i in 1:3
        @test step(plain) == step(ema)
        online = Mimic.deploy(ema; online=true)
        deployed = Mimic.deploy(ema)
        live = ema.core.policy
        @test online.base.parameters == live.parameters == Mimic.deploy(plain).base.parameters
        expected = i == 1 ? live.parameters : blend(previous.base.parameters,live.parameters)
        @test deployed.base.parameters == expected
        @test (deployed.base.parameters == live.parameters) == (i == 1)
        @test online.base.parameters.encoder.layer_1.weight !== live.parameters.encoder.layer_1.weight
        @test deployed.base.parameters.decoder.layer_1.weight !== ema.averaged.base.parameters.decoder.layer_1.weight
        @test online.head.scale !== ema.averaged.head.scale
        for field in (:sensor_moments,:goal_moments)
            a, b, c = getproperty.((online.base,deployed.base,live),field)
            @test a.count == b.count == c.count == 4i
            @test a.average == b.average == c.average && a.variance == b.variance == c.variance
            @test a.average !== c.average && b.average !== c.average
            @test a.variance !== c.variance && b.variance !== c.variance
        end
        if i == 2
            @test Mimic.refresh_curriculum!(plain,NE.Env(model)) ==
                  Mimic.refresh_curriculum!(ema,NE.Env(model))
        end
        previous = deployed
    end
end
