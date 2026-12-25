@testset "Two released depth policies on the G1 sim2sim course" begin
    root = ENV["RPL_ROOT"]
    paths = R.checkpoint_paths(root)
    sim = R.Simulator(root)
    try
        @test sim.ticks==0
        frame = R.sim_depth(sim)
        @test size(frame)==(48,27,2) && 0.1f0 <= minimum(frame) < maximum(frame) <= 2
        @test frame[:,:,1] != frame[:,:,2]
        @test_throws ArgumentError R.sim_step!(sim,zeros(29);forces=zeros(2,3))
        for file in (paths.holosoma,paths.original)
            net = R.load_student(file)
            for (position,vx) in (((0,0,0.793),0.5),((0,0,0.793),-0.5),
                                  ((0,0,0.793),0.0),((2.5,-2,1.543),0.0))
                R.reset_sim!(sim;position)
                commands = (i<=24 || vx==0 ? R.Command() : R.Command(;vx,stand=1) for i=1:100)
                out = R.simulate(sim,net,commands)
                @test out.completed==100
                @test out.peak_tilt < 25
                if vx!=0
                    @test sign(vx)*out.displacement[1] > 0.15
                end
            end
        end
    finally
        close(sim)
    end
    close(sim)
    @test_throws ArgumentError R.sim_state(sim)
end

@testset "Training rollouts, command resets and bootstrap" begin
    root = ENV["RPL_ROOT"]
    rng = MersenneTwister(183)
    teachers = R.load_teachers(root)
    mdir = joinpath(root,"rpl_training","data","motions","g1","falcon_accad_all")
    motions = filter(p->endswith(p,".npz"),readdir(mdir;join=true))
    @test length(motions) == 252
    @test all(p -> size(R.load_upper_motion(p).position,1)==14,motions)
    env = R.TrainingEnv(root,:stairs_up;max_steps=4,rng,motions)
    try
        @test_throws ArgumentError R.expert_rollout!(teachers[3],[env,env];steps=1)
        batch = R.expert_rollout!(teachers[3],[env];steps=6,rng)
        @test batch.dones == Bool[0 0 0 1 0 0]
        @test env.sim.ticks == 2
        @test all(isfinite,batch.returns) && all(isfinite,batch.advantages)
        @test size(batch.actions) == (29,6)
        @test batch.scan == batch.critic_scan
        @test !iszero(batch.state[1:460,5])
        @test isfinite(R.expert_update!(R.ExpertPPO(teachers[3]),batch;
                            epochs=1,minibatches=1,rng).lower.actor_loss)
    finally
        close(env)
    end
    net = R.load_student(R.checkpoint_paths(root).holosoma)
    envs = R.TrainingEnv[]
    try
        for kind in R.TERRAINS
            push!(envs,R.TrainingEnv(root,kind;preset=:distill,max_steps=4,motions,rng))
        end
        batch = R.dagger_rollout!(net,teachers,envs;steps=6)
        @test batch.routes == repeat(0:3,6)
        @test count(batch.dones)==4
        @test all(isfinite,batch.labels)
        @test batch.actions ≈ R.student_action(net,batch.state,batch.depth,batch.velocity) atol=5f-5
        d = R.DAgger(net;learning_rate=1f-5,warmup=0)
        metrics = R.dagger_update!(d,batch;epochs=1,minibatches=2,rng)
        @test metrics.updates==2 && isfinite(metrics.loss)
        mktempdir() do dir
            template = R.checkpoint_paths(root).holosoma
            out = R.export_student(joinpath(dir,"updated.onnx"),net,template)
            saved = R.load_export(out,template)
            @test saved.params == net.params
            @test saved.params != R.load_student(template).params
        end
    finally
        foreach(close,envs)
    end
end
