@testset "Initial launch limit and stride feedback" begin
    scale = collect(range(0.1,1.1;length=29))
    standing = StandingPolicy(zeros(29),zeros(93),scale,zeros(7))
    neutral = fill(0.12,29)
    base = GaitPolicy(standing,neutral,fill(0.55,29),zeros(39))
    feedback = zeros(Float32,16,68,55)
    feedback[1,68,:] .= 0.48
    feedback[7,68,:] .= -0.48
    feedback[4,68,:] .= 0.20
    targets = zeros(Float32,29,55)
    targets[1,:] .= 0.4
    targets[7,:] .= -0.4
    targets[:,end] .= 0.2
    tracker = GaitLQRPolicy(base,25,50,zeros(Float32,63,55),targets,feedback,
        zeros(Float32,4,68,2),zeros(4),zeros(4),zeros(12),0)
    old = RecoveryGait(tracker,fill(0.15,36))
    obs = zeros(Float32,93)
    obs[3] = -1
    gait_action!(old,obs,0)
    @test_throws ArgumentError LimitedGait(old;limit=0)
    @test_throws ArgumentError LimitedGait(old;limit=-1)
    @test_throws ArgumentError LimitedGait(old;limit=NaN)
    @test_throws ArgumentError LimitedGait(old;limit=Inf)
    p = LimitedGait(old)
    g = p.recovery.gait
    @test p.limit==0.05 && g !== old.gait
    @test g.base.age==0 && old.gait.base.age==1
    @test_throws ArgumentError gait_action!(p,obs,2)
    @test_throws DimensionMismatch gait_action!(p,obs[2:end],1)
    @test_throws DimensionMismatch policy_action(p,zeros(93,9),Float32[],0)
    function target(c)
        neutral .+ scale .* gait_action!(p,obs,c)
    end
    @test all(target(0) ≈ base.pose for _ in 1:51)
    for i in 1:30
        # Command 0 at the stride boundary enters a five-step brake.
        expected = Float64.(targets[:,i<=25 ? i : i+25])
        expected[[1,4,7]] .+= (i<=25 ? [0.05,0.05,-0.05] : Float64.(feedback[[1,4,7],68,i+25]))
        @test target(Int(i<=25)) ≈ expected
    end
    @test g.index==0 && p.recovery.braked
    @test target(0) ≈ base.pose
    # Restart residual adds 0.15 to the fourth joint's 0.20 correction.
    @test target(1)[4] ≈ 0.35
    @test g.index==1
    @test old.gait.index==0 && old.gait.base.age==1 && !old.braked
    io = IOBuffer()
    serialize(io,p)
    restored = deserialize(seekstart(io))
    history = repeat(obs,1,10)
    @test all(policy_action(restored,history,Float32[],1)==gait_action!(p,obs,1) for _ in 1:25)
    # Exercise group scaling on a frame in the repeating stride after
    # the restart offset has faded.
    g.index = g.walk
    p.recovery.heading.walking_steps = g.walk
    fill!(g.prior,0.6)
    fill!(g.brake_prior,0.7)
    desired = Float64.(g.targets[:,g.index])
    delta = [0.4,-0.2,0.02,zeros(9)...,ones(17)...]
    actions = (desired .+ delta .- neutral) ./ scale
    @test SVM._limit_tracking!(p,actions) === actions
    angles = actions .* scale .+ neutral .- desired
    @test angles[1:3] ≈ [0.08,-0.04,0.004]
    @test angles[13:29] ≈ ones(17)
    @test iszero(g.prior) && g.brake_prior==fill(0.7,4)
    # A small correction leaves both raw actions and observer unchanged.
    fill!(g.prior,0.6)
    small = (desired .+ 0.09 .- neutral) ./ scale
    @test SVM._limit_tracking!(p,copy(small)) == small
    @test g.prior == fill(0.6,4)
    @test reset!(p) === p
    @test !p.recovery.braked && iszero(g.prior) && g.index==g.base.age==0
    @test p.recovery.heading.walking_steps==0
    @test target(1) ≈ base.pose
end
