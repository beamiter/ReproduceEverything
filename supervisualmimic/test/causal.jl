@testset "Causal imagination from replay" begin
    @test TrainingConfig().wm_updates == 10
    @test TrainingConfig(wm_updates=1).wm_updates == 1
    @test_throws ArgumentError SVM._validate(TrainingConfig(wm_updates=0))
    @test_throws ArgumentError SVM._sample_causal(Xoshiro(1),NamedTuple[],2)

    # Each column carries its source frame number. The simulator state
    # after the last action has a sentinel value and must never be sampled.
    frames = 200
    clip = (;frames,positions=zeros(36,frames),velocities=zeros(35,frames),
            directions=zeros(Float32,15,frames))
    clip.positions[1,:] .= 1:frames
    clip.positions[4,:] .= 1
    clip.directions[1,:] .= 1:frames
    cfg = TrainingConfig(wm_steps=11,horizon=4,proprio_noise=false)
    function window(start,n)
        ref, commands = SVM._replay_reference(clip,start,cfg)
        states = copy(ref[:,1:n+1])
        states[:,end] .= NaN
        tile(width) = repeat(ref[1:1,1:n],width,1)
        (;states, actions=tile(29), sensors=tile(93), boxes=[start], ref, commands)
    end
    short, long = window(189,1), window(21,11)
    @test size(long.ref) == (71,cfg.wm_steps+cfg.horizon+45)
    @test size(long.commands) == (15,cfg.wm_steps+cfg.horizon)
    @test size(short.ref,2) == size(short.commands,2) == 12
    @test !Base.mightalias(long.commands,clip.directions)
    samples = SVM._sample_causal(Xoshiro(1),[short,long],64)
    ids = rand(Xoshiro(1),1:12,64)
    @test all(((i == 1 ? short : long),max(1,i-1)) === sample for (sample,i) in zip(samples,ids))
    @test all(isfinite(w.states[1,i]) for (w,i) in samples)

    tr = (;config=cfg,rng=Xoshiro(1))
    data = SVM._imagination(tr,[(short,1),(long,3),(long,11),(window(189,11),11)])
    @test data.boxes == [[189],[21],[21],[189]]
    @test data.prev[1,:] == [0,22,30,198]
    @test data.poses[1,1,1:5] == fill(189,5)
    @test data.poses[1,2,1:5] == [21,21,21,22,23]
    @test data.poses[1,3,1:5] == 27:31
    @test data.history[1:93:end,1] == fill(189,9)
    @test data.history[1:93:end,2] == [fill(21,8);22]
    @test data.history[1:93:end,3] == 22:30
    @test data.commands[1,3,:] == 31:35
    @test data.refs[1,3,:,end] == 35:5:80
    @test data.commands[1,4,:] == [199,200,200,200,200]
    @test data.refs[1,4,:,end] == fill(200,10)
    @test iszero(data.jitter)

    # Re-noise replayed predecessors, but all reset padding must share one
    # realization. Never corrupt the replay buffer or previous actions.
    tr_noisy = (;config=TrainingConfig(horizon=4),rng=Xoshiro(1))
    original = copy(long.sensors)
    noisy = SVM._imagination(tr_noisy,[(long,3),(long,3)])
    past = reshape(noisy.history,93,9,2)
    @test all(past[:,1:8,1] .== past[:,1,1])
    @test past[1:64,1,1] != past[1:64,1,2]
    @test all(past[65:end,1,1] .== 21)
    @test long.sensors == original
end

@testset "Vision-only recipe" begin
    ours = TrainingConfig()
    vision = TrainingConfig(recipe=:no_tracker)
    @test ours.recipe === :ours
    @test SVM._tracker_count(ours,6) == 3
    @test SVM._tracker_count(vision,1) == 0
    @test SVM._tracker_count(vision,6) == 0
    @test_throws ArgumentError SVM._tracker_count(vision,0)
    @test_throws ArgumentError SVM._tracker_count(ours,3)
    @test_throws ArgumentError SVM._validate(TrainingConfig(recipe=:unknown))

    if get(ENV,"SVM_TRAIN_TEST","0") == "1"
        s = Simulator()
        try
            dir = joinpath(SVM.asset_root(),"php_g1_npz_split","train")
            file = first(filter(x -> startswith(basename(x),"low_step__"),readdir(dir;join=true)))
            clip = load_clip(file,s.meta;variant=0)
            cfg = TrainingConfig(recipe=:no_tracker,wm_steps=2,horizon=2,
                                 wm_updates=1,critic_epochs=1)
            tr = Trainer(s;config=cfg)
            p = tr.actor.params
            motion = deepcopy(p.motion)
            vision_weights() = [copy(w) for w in (p.cnn[1].w,p.encoder.output.w,p.decoder.output.w)]
            before = vision_weights()
            metrics = train_iteration!(tr,s,[clip];starts=[1])
            @test all(isfinite,metrics)
            @test iszero(metrics.latent_bc)
            @test iszero(tr.goal.count)
            @test tr.obs.count == metrics.transitions > 0
            @test p.motion == motion
            @test all(before .!= vision_weights())
            @test tr.world.optimizer.state.output.b.step == cfg.wm_updates
            # With two vision slots the first must also receive an image.
            data = SVM._imagination(tr,fill((only(tr.replay),1),2))
            pixels = SVM._read_camera!(tr,s,data,data.poses[:,:,5],1)
            @test all(col -> !iszero(col),eachcol(pixels))
        finally
            close(s)
        end
    end
end
