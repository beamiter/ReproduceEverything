@testset "Gyro heading and phase-aligned hip correction" begin
    scale = ones(29)
    scale[3],scale[9] = 0.25,0.5
    standing = StandingPolicy(zeros(29),zeros(93),scale,zeros(7))
    base = GaitPolicy(standing,zeros(29),zeros(29),zeros(39))
    p = GaitLQRPolicy(base,4,8,zeros(Float32,63,10),zeros(Float32,29,10),
        zeros(Float32,16,68,10),zeros(Float32,4,68,2),zeros(4),zeros(4),zeros(12),0)
    h = SVM.HeadingState()
    obs = zeros(93)
    function steer(index)
        p.index = index
        SVM._steer!(h,p,obs,zeros(29))
    end

    # Two rad/s in world yaw, even with a rolled body and no yaw
    # measurement. Integration during standing preserves the initial line.
    obs[2:3] .= [-0.6,-0.8]
    obs[5:6] .= [1.2,1.6]
    @test iszero(steer(0))
    @test h.yaw ≈ 0.04
    # At a pitch singularity heading is unobservable. Never divide by zero.
    obs[1:3] .= [1,0,0]
    @test iszero(steer(0)) && isfinite(h.yaw)
    obs[1:6] .= [0,0,-1,0,0,0]

    @test all(iszero(steer(i)) for i in 1:8)
    @test h.correction == 0.015
    a = steer(5)
    @test a[3]*scale[3] ≈ 0.015
    @test a[9]*scale[9] ≈ -0.015
    @test count(!iszero,a)==2
    @test iszero(steer(6))
    @test steer(7) ≈ -a
    @test iszero(steer(8))
    @test iszero(steer(9))
    @test h.walking_steps == h.yaw_sum == h.correction == 0
    @test h.yaw ≈ 0.04
    @test iszero(steer(1))
    @test reset!(h) === h
    @test h.yaw == h.yaw_sum == h.correction == h.walking_steps == 0

    # Opposite heading error must reverse the steering direction.
    h.yaw = -0.4
    @test all(iszero(steer(i)) for i in 1:8)
    @test steer(5) ≈ -a
end
