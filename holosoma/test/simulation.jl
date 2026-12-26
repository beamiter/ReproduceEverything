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
