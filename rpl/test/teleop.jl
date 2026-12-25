@testset "G1 wrist-locked hand points and translation IK" begin
    # Computed independently from the joint origins and axes in the RPL
    # g1_29dof.urdf. The two shoulder translations differ by 0.01 mm.
    upper = repeat([0.3,-0.2,0.1,0.5,0.,0.,0.],2)
    hands = R.hand_positions(upper)
    @test hands.left ≈ [0.22274771556177,0.058260764260175,-0.12852123611534] atol=1e-12
    @test hands.right ≈ [0.19450638016328,-0.13293335480233,-0.14940692222400] atol=1e-12
    upper[[5,6,7,12,13,14]] .= 0.4
    @test R.hand_positions(upper) == hands
    for side in (-1,1)
        q = upper[1:4]
        fk(x) = R._arm_fk(x,side)
        dx = Matrix(I,4,4) .* 1e-6
        numerical = hcat([(fk(q+d).tip-fk(q-d).tip)/2e-6 for d in eachcol(dx)]...)
        @test fk(q).jac ≈ numerical atol=1e-9
    end
    # Independent nonlinear least-squares solution with the same target,
    # measured pose and regularizers. Joint limits are inactive here.
    ik = R.ArmIK()
    q = R.solve_arms!(ik,ik.left,ik.right,zeros(14))
    @test ik.converged && eltype(q) === Float32
    @test q[1:4] ≈ [0.33271371,0.05916577,0.05745017,-0.23848945] atol=1e-6
    @test q[8:11] ≈ [0.33271735,-0.05916502,-0.05747731,-0.23849171] atol=1e-6
    @test iszero(q[[5,6,7,12,13,14]])
    left = copy(ik.left)
    held = R.solve_arms!(ik,left .+ 0.5,ik.right,upper;max_iter=1)
    @test ik.left ≈ left .+ 0.01
    @test !ik.converged && held[1:4] == Float32.(upper[1:4])
    @test_throws DimensionMismatch R.hand_positions(zeros(8))
    @test_throws ArgumentError R.solve_arms!(ik,fill(NaN,3),ik.right,upper)
    filter = R.ArmIK()
    for i in (1.,1.,2.,3.)
        @test R._filter_arms!(filter,fill(i,8)) == fill(i,8)
    end
    @test R._filter_arms!(filter,fill(4.,8)) ≈ fill(3.,8)
    @test R._filter_arms!(filter,fill(4.,8)) ≈ fill(3.,8)
    @test R._filter_arms!(filter,fill(5.,8)) ≈ fill(4.,8)
end

@testset "FALCON wireless input events" begin
    p = R.Teleop()
    q = zeros(14)
    @test length(R.FALCON_JOYSTICK_COMMANDS) == 28
    @test R.gamepad_step!(p,q;ly=0.9).vx == 0
    @test p.phase == 30 && iszero(p.upper)
    @test R.gamepad_step!(p,q;key="R2").stand == 1
    @test p.phase == 10 && !iszero(p.upper)
    @test R.gamepad_step!(p,q;key="R2").stand == 1 # held
    c = R.gamepad_step!(p,q;ly=0.9,lx=0.5,rx=0.4)
    @test (c.vx,c.vy,c.yaw_rate) == (0.9f0,0f0,-0.4f0)
    @test R.gamepad_step!(p,q;key="R1+left",ly=0.3).vx == 0.9f0
    @test p.phase == 0 && p.left[2] ≈ 0.15 && p.right[2] ≈ -0.15
    @test R.gamepad_step!(p,q;ly=0.1).vx == 0
    @test R.gamepad_step!(p,q;key="R2").stand == 0
    for key in ("start","A+up","L1+R1","B+down","Y+up","select+right","R1+up","X+down")
        R.button!(p,key)
    end
    c = R.teleop_step!(p,q;vx=1.0,vy=0.2,yaw_rate=0.3)
    @test p.mode === :active && c.vx == 0.1f0 && c.vy == c.yaw_rate == 0
    @test c.height == 0.65f0 && c.waist == (0.1f0,0f0,-0.05f0)
    @test p.left ≈ [0.35,0.15,0.03] && p.right ≈ [0.35,-0.15,0.03]
    R.button!(p,"R2")
    @test p.height == 0.75
    R.button!(p,"L2")
    @test p.vx == p.yaw_rate == 0
    R.button!(p,"A+left")
    R.button!(p,"Y+right")
    @test p.kp_level ≈ 1.09
    R.button!(p,"A+B")
    @test p.kp_level == 1
    hist = R.ObservationHistory()
    hist.tick = 3
    hist.actor[1] = 2
    R.button!(p,"A+X";history=hist)
    @test p.mode === :init && hist.tick == 0 && hist.actor[1] == 2
    R.button!(p,"B+Y")
    @test p.mode === :stopped
    @test_throws ArgumentError R.button!(p,"unknown")
end

@testset "Gamepad servo gating and depth fault handling" begin
    c = R.OperatorPolicy(R.random_student(MersenneTwister(17)))
    x = zeros(Float32,71)
    x[4] = 1
    x[8:36] .= R.DEFAULT_ANGLES .+ 0.03f0
    captures = Ref(0)
    capture() = (captures[] += 1; fill(0.7f0,48,27,2))
    idle = R.operator_step!(c,x,capture)
    @test idle.mode === :stopped && idle.targets == x[8:36]
    @test c.policy.previous == idle.prediction.action && !iszero(c.policy.previous)
    start = R.operator_step!(c,x,capture;key="start")
    @test start.mode === :active && start.targets == start.prediction.targets
    @test start.prediction.obs.actor_state_obs[461:489] == idle.prediction.action
    @test !iszero(collect(start.command.upper))
    held = R.operator_step!(c,x,capture;key="R1+up",stale_s=0.4)
    @test held.mode === :active && held.stale && c.pad.left[1] ≈ 0.35
    gain = R.operator_step!(c,x,capture;key="Y+right")
    @test gain.kp_level ≈ 1.1 && captures[] == 1
    aborted = R.operator_step!(c,x,capture;stale_s=0.51)
    @test aborted.mode === :init && aborted.targets == x[8:36] && captures[] == 2
    @test c.policy.history.tick == 1
    recovering = R.operator_step!(c,x,capture)
    @test recovering.mode === :init && !recovering.stale
    @test recovering.targets ≈ x[8:36] .+ (R.DEFAULT_ANGLES .- x[8:36]) ./ 500
    @test R.operator_step!(c,x,capture;key="start",failed=true).mode === :init
    @test R.operator_step!(c,x,capture;key="start").mode === :init
    R.operator_step!(c,x,capture)
    @test R.operator_step!(c,x,capture;key="start").mode === :active
    @test R.operator_step!(c,x,capture;key="B+Y").mode === :stopped
    @test_throws ArgumentError R.operator_step!(c,x,capture;stale_s=-1)
end
