@testset "Closed-loop on the official robots" begin
    for name in POLICIES
        p = load_policy(name)
        s = Simulator(p)
        try
            x = state(s)
            @test x[8:36] == H.home(p)
            @test_throws DimensionMismatch advance!(s,zeros(28))
            @test_throws ArgumentError advance!(s,fill(Inf,29))
            if H.tracking(p)
                run = rollout(s)
                @test run.steps == size(p.clip,2)
                @test run.torso_rmse < .25
                @test run.joint_rmse < .25
            else
                cmd = t->(50 <= t < 400 ? .5 : 0.,0.,0.)
                run = rollout(s;steps=500,command=cmd)
                @test run.displacement[1] > 2
                @test run.velocity_rmse[1] < .3
                @test run == rollout(s;steps=500,command=cmd)
            end
            @test !run.fell
            @test reset!(s) == x
            if name == :g1_ppo
                sites = H._landmarks(s)
                y,J = H._markers(s,x,sites)
                for i in (1,3,10,14,17,28)
                    moved = copy(x)
                    moved[7+i] += 1e-6
                    z,_ = H._markers(s,moved,sites;jacobian=false)
                    @test vec(z-y)./1e-6 ≈ J[:,i] atol=1e-6
                end
                ret = retarget(s,load_climb()[:,:,1:20:end])
                @test ret.mpjpe < ret.home_mpjpe
                @test all(H.G1_LO .<= ret.poses[8:end,:] .<= H.G1_HI)
                @test_throws ArgumentError retarget(s,zeros(3,53,1))
            end
        finally
            close(s)
        end
        @test_throws ArgumentError state(s)
        @test isnothing(close(s))
    end
end

@testset "Retargeted motion round trip and replay boundaries" begin
    mktempdir() do dir
        path = joinpath(dir,"clip.npz")
        s = Simulator(load_policy(:g1_ppo))
        poses = try
            @test_throws ArgumentError train_round!(Trainer(s.policy),s;start_frame=0)
            retarget(s,load_climb()[:,:,1:13]).poses
        finally
            close(s)
        end
        info = export_motion(poses,path)
        @test info == (frames=6,bodies=51,seconds=.1,fps=50)
        @test_throws ArgumentError export_motion(poses,path)
        p = load_policy(:dance_fastsac;motion=path)
        @test p.clip[1:29,1] ≈ poses[8:end,1]
        @test p.clip[1:29,end] ≈ poses[8:end,end]
        @test H._ref_rot(p,1) ≈ H._torso(poses[:,1]) atol=1e-6
        sim = Simulator(p)
        try
            run = rollout(sim;start_frame=4)
            @test run.steps == run.requested == 2
            @test run.motion_sha256 == motion_sha256(p)
            @test_throws ArgumentError train_round!(Trainer(load_policy(p.name)),sim;steps=2)
            tr = Trainer(p)
            stats = train_round!(tr,sim;steps=9,start_frame=4)
            @test (stats.start_frame,stats.last_frame,stats.falls) == (4,0,0)
            @test findall(t->t.boundary,tr.replay) == [2,8,9]
            @test all(!t.terminal for t in tr.replay)
            @test tr.replay[2].next[91:148] == p.clip[1:58,6]
            @test tr.replay[3].obs[91:148] == p.clip[1:58,1]
            @test tr.replay[3].obs == tr.replay[9].obs
            @test all(iszero,tr.replay[3].obs[1:29])
        finally
            close(sim)
        end
    end
end
