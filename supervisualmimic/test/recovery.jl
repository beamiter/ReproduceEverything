@testset "Restart feedback after a completed brake" begin
    scale = fill(0.5,29)
    base = StandingPolicy(zeros(29),zeros(93),scale,zeros(7))
    gait = GaitPolicy(base,zeros(29),zeros(29),zeros(39))
    tracker = GaitLQRPolicy(gait,25,50,zeros(Float32,63,55),zeros(Float32,29,55),
        zeros(Float32,16,68,55),zeros(Float32,4,68,2),zeros(4),zeros(4),zeros(12),0)
    weights = [fill(0.03,12);fill(-0.09,12);fill(0.06,12)]
    @test_throws DimensionMismatch RecoveryGait(tracker,zeros(12))
    @test_throws ArgumentError RecoveryGait(tracker,fill(Inf,36))
    p = RecoveryGait(tracker,weights)
    @test p.gait !== tracker && p.gait.base !== tracker.base
    fill!(weights,0)
    obs = zeros(Float32,93)
    obs[3] = -1
    @test_throws ArgumentError gait_action!(p,obs,2)
    @test_throws DimensionMismatch gait_action!(p,obs[2:end],0)
    @test_throws DimensionMismatch policy_action(p,zeros(93,9),Float32[],0)
    @test all(iszero(gait_action!(p,obs,1)) for _ in 1:75)
    @test p.gait.index==25 && !p.braked
    @test iszero(gait_action!(p,obs,0))
    @test !p.braked
    @test all(iszero(gait_action!(p,obs,1)) for _ in 1:4)
    @test p.gait.index==0 && p.braked
    @test iszero(gait_action!(p,obs,0))
    @test p.heading.walking_steps == 0
    actions = [gait_action!(p,obs,1) for _ in 1:40]
    @test all(iszero(a[13:29]) for a in actions)
    @test [actions[i][1] for i in (1,7,13,25,31,36,37)] ≈ [0.06,-0.06,-0.18,0.12,0.06,0.01,0.0]
    @test all(a[1:12] == fill(a[1],12) for a in actions)
    @test iszero(gait_action!(p,obs,1))
    io = IOBuffer()
    serialize(io,p)
    restored = deserialize(seekstart(io))
    history = repeat(obs,1,10)
    for c in [fill(0,22);fill(1,5)]
        @test policy_action(restored,history,Float32[],c) == gait_action!(p,obs,c)
    end
    @test reset!(p) === p
    @test !p.braked && p.gait.index == p.heading.walking_steps == p.heading.yaw == 0
    @test all(iszero(gait_action!(p,obs,1)) for _ in 1:75)
    @test tracker.index==tracker.base.age==0
end
