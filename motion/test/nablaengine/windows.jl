@testset "Finite actor windows and replay tails" begin
    model = hinge_model(;decimation=2)
    clip = zeros(Float32,15,7)
    clip[3:4,:] .= 1
    clip[8,:] .= range(-0.05f0,0.05f0;length=7)
    library = SM.MotionLibrary([clip])
    cfg = SM.TrainingConfig(wm_hidden=(8,),actor_hidden=(8,),critic_hidden=(8,),
        goal_frames=2,goal_stride=1,latent_dim=4,horizon=3,wm_steps=2,actor_batch=3,
        critic_epochs=1,critic_minibatches=1,replay_capacity=64)
    tracker = Mimic.Tracker(Mimic.NablaMimic(),[NE.Env(model)],library;config=cfg)
    envs = [NE.Env(model) for _ in 1:3]
    @test_throws ArgumentError Mimic.nabla_iteration!(tracker,envs;objective=:unknown)
    @test_throws ArgumentError Mimic.nabla_iteration!(tracker,envs;delta=NaN32)
    @test isempty(tracker.core.replay)

    # Two lanes end on the first action. The last lane keeps its own
    # gradient even when all other columns have been padded with zeros.
    active = Bool[false,false,true]
    x = clip[:,1:3]
    u = Float32[NaN NaN 0.01]
    step(a,b) = Mimic.physics_step(envs,a,b,0.001f0,active)
    @test step(x,u)[:,1:2] == x[:,1:2]
    dx,du = Zygote.gradient((a,b) -> sum(step(a,b)),x,u)
    @test all(isone,dx[:,1:2]) && iszero(du[:,1:2])
    @test isfinite(du[1,3]) && !iszero(du[1,3])
    @test_throws DimensionMismatch Mimic.physics_step(envs,x,u,0.001f0,Bool[true])
    starts = (state=clip[:,[6,6,1]],previous_action=zeros(Float32,1,3),
              clip=[1,1,1],frame=[7,7,2])
    @test Mimic.window_lengths(library,starts) == [1,1,6]
    c = tracker.core
    width = size(c.critic.parameters.layer_1.weight,2)
    tape = (observations=zeros(Float32,width,3,4), rewards=zeros(Float32,1,3,3),
        dones=zeros(Float32,1,3,3), features=zeros(Float32,length(c.policy.sensor_moments.average),3,3),
        goals=zeros(Float32,length(c.policy.goal_moments.average),3,3), actions=zeros(Float32,1,3,3))
    score(d,bootstrap) = Mimic.nabla_window(tracker,envs,starts,d,tape,5f-4,bootstrap)
    report(b) = Zygote.withgradient(d->score(d,b),zero(tape.actions))
    a = report(false)
    g = only(a.grad)
    @test iszero(g[:,1:2,2:3]) && all(!iszero,g[:,3,2:3])
    @test all(isone,tape.dones[:,1:2,:])
    @test tape.dones[1,3,3] < 0.5
    @test a.val == Mimic.reward_return(tape,cfg.gamma)
    @test a.val ≈ (sum(tape.rewards[:,:,1]) + cfg.gamma*tape.rewards[1,3,2] +
        cfg.gamma^2*tape.rewards[1,3,3])/3
    z = zero(tape.actions)
    z[:,1:2,2:3] .= 0.15f0
    @test score(z,false) == a.val
    boot = report(true)
    @test !iszero(only(boot.grad)[:,1:2,2:3])
    for layer in values(c.critic.parameters)
        hasproperty(layer,:weight) && fill!(layer.weight,0f0)
    end
    fill!(last(values(c.critic.parameters)).bias,0.5f0)
    b = report(false)
    @test a.val == b.val && only(b.grad) == g
    @test boot.val != report(true).val

    # Exercise a complete actor/critic update with clips shorter than the
    # nominal horizon, including regression on valid columns only.
    t = Mimic.Tracker(Mimic.NablaMimic(),[NE.Env(model)],SM.MotionLibrary([clip[:,1:2]]);config=cfg)
    before = deepcopy(t.core.policy.parameters)
    result = Mimic.nabla_iteration!(t,envs;objective=:window,delta=0.002f0,collect_steps=4)
    @test result.samples == 3
    @test result.window_return == result.reward_return && result.bootstrap_return == 0
    @test result.target_rms ≈ 0.002f0
    @test result.losses[1] ≈ result.target_rms^2
    @test t.core.policy.parameters != before && t.iteration == 1 && t.world_opt.step == 0
    @test isfinite(result.critic_loss) && all(iszero,SM.simulation_time.(envs))
end

@testset "NablaMimic actor configuration" begin
    args = ["nablamimic","robot.xml","60","30","out","example.npz"]
    opts = NativeCLI.tracking_options([args;"--actor-objective";"window";"--target-rms";"0.002";
                                      "--seed";"0";"--exploration";"0"])
    @test opts.objective === :window && opts.target_rms == 0.002f0
    @test opts.seed == 0 && opts.exploration == 0f0
    @test Mimic.nabla_defaults(false) == (objective=:bootstrap,target_rms=0.02f0)
    @test Mimic.nabla_defaults(true).objective === :window
    for (flag,value) in (("--actor-objective","unknown"),("--target-rms","NaN"),
                         ("--target-rms","0"),("--exploration","Inf"),("--exploration","-1"),
                         ("--seed","-2"))
        @test_throws ErrorException NativeCLI.tracking_options([args;flag;value])
    end
    for (flag,value) in (("--actor-objective","bootstrap"),("--seed","2"),
                         ("--exploration","0"),("--target-rms","0.005"))
        @test_throws ErrorException NativeCLI.tracking_options([args;flag;value;flag;value])
        @test_throws ErrorException NativeCLI.main(["xmimic";args[2:end];flag;value])
    end
end
