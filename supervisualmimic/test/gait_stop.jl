@testset "Cyclic LQR tracking and braking" begin
    standing = StandingPolicy(zeros(29),zeros(93),ones(29),zeros(7))
    base = GaitPolicy(standing,zeros(29),zeros(29),zeros(39))
    base.age = 38
    # A two-cycle synthetic linear plant. The first joint is controllable.
    # Its next offset also depends on the unobserved pelvis height.
    period,walk,n = 3,6,8
    dyn = zeros(67,79,n)
    dyn[6,6,:] .= 0.8
    dyn[6,64,:] .= 0.3
    dyn[64,64,:] .= 0.5
    dyn[6,68,:] .= 1
    ref = zeros(67,n)
    ref[64,:] .= range(0.,0.07;length=n)
    targets = zeros(29,n)
    targets[2,:] .= 1:n
    p = SVM._lqr_controller(base,ref,targets,dyn,period,walk,1.,10.)
    @test base.age == 38 && p.base.age == 0
    @test size(p.feedback) == (16,68,n)
    @test all(isfinite,p.feedback) && all(isfinite,p.brake)
    @test p.brake[1,end,1] ≈ -0.03
    @test p.feedback[13,end,walk] ≈ 0.03
    obs = zeros(Float32,93)
    @test_throws ArgumentError gait_action!(p,obs,-1)
    @test_throws ArgumentError gait_action!(p,fill(NaN,93),1)
    @test_throws DimensionMismatch gait_action!(p,obs[1:92],1)
    @test_throws DimensionMismatch policy_action(p,zeros(93,9),Float32[],1)
    @test p.index == 0 && p.base.age == 0
    @test all(iszero(gait_action!(p,obs,1)) for _ in 1:50)
    obs[7] = 0.1f0
    action = gait_action!(p,obs,1)
    @test -0.1 < action[1] < 0
    @test action[2] == 1
    @test [gait_action!(p,obs,0)[2] for _ in 1:5] == [2,3,7,8,0]
    @test p.index == 0
    obs[7] = 0
    @test [gait_action!(p,obs,1)[2] for _ in 1:12] == [1:6;4:6;4:6]
    io = IOBuffer()
    serialize(io,p)
    q = deserialize(seekstart(io))
    for command in [1,1,0,0,0,0,1]
        @test gait_action!(p,obs,command) == policy_action(q,zeros(93,10),Float32[],command)
    end
    SVM._reset_policy!(p)
    @test p.index == p.base.age == 0
    @test iszero(p.prior) && iszero(p.brake_prior)

    # Lateral feedback applies to both initial commands. It is not
    # re-applied during subsequent stops or arbitrary stand intervals.
    p.landing[[3,7,11]] .= [1.,2.,3.]
    obs[2] = 0.125
    for command in (0,1)
        reset!(p)
        action = gait_action!(p,obs,command)
        @test action[[2,8]] == [0.125,0.125]
        @test action[[4,10]] == [0.25,-0.25]
        @test action[[1,5,7,11]] == [-0.125,-0.125,0.125,0.125]
        @test action[[6,12]] == [0.35,0.35]
        for _ in 2:50
            gait_action!(p,obs,command)
        end
        @test iszero(gait_action!(p,obs,0))
    end
end
