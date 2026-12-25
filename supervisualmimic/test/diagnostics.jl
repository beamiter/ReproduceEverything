@testset "Reference-relative rollout diagnostics" begin
    positions = zeros(36,5)
    positions[1,:] .= 0:4
    positions[3:4,:] .= 1
    # Reference rolls over on the first transition, then stands back up.
    positions[3:7,2] .= (0.32,0,1,0,0)
    clip = (;positions,velocities=zeros(35,5),frames=5)
    stats = (steps=4,distance=0.0,obstacles=1,crossed=1)
    d = SVM._Deviation()
    observe(t,q,v=zeros(35)) = SVM._deviation!(d,clip,t,SVM._reference_frame!(nothing,t,q),
                                                q,v,0.25,0.8,1.0)
    observe(1,positions[:,2])
    @test d.roll_steps == 1 && !d.lost && isnothing(d.first_stray)
    q = positions[:,3]
    q[3] -= 0.25
    q[1] += 1
    observe(2,q)
    @test !d.lost && d.near_steps == 1  # strict height and radius inequalities
    q = positions[:,4]
    q[3] -= 0.251
    observe(3,q)
    @test d.lost && d.first_stray == 3 && d.first_stray_frame == 4
    @test d.first_stray_cause == :height
    unfinished = SVM._diagnostic_summary(d,merge(stats,(steps=3,)),clip,0.5)
    @test unfinished.failed && !unfinished.finished && !unfinished.crossed_all_on_feet
    observe(4,positions[:,5])
    result = SVM._diagnostic_summary(d,stats,clip,0.5)
    @test result.finished && !result.failed && result.crossed_all_on_feet
    @test result.strayed && result.recovered && !result.lost
    @test result.stray_share == 1/4 && result.on_course == 1/2
    @test result.max_height_error ≈ 0.251
    @test result.max_tilt_error == result.velocity_error == result.heading_error == 0
    @test SVM._diagnostic_summary(d,merge(stats,(distance=0.5,)),clip,0.5).failed
    @test !SVM._diagnostic_summary(d,merge(stats,(obstacles=0,crossed=0)),clip,0.5).crossed_all

    # The same inversion against an upright reference is a final tilt error.
    d = SVM._Deviation()
    q = positions[:,5]
    q[4:7] .= (0,1,0,0)
    SVM._deviation!(d,clip,1,5,q,zeros(35),0.25,0.8,1.0)
    result = SVM._diagnostic_summary(d,merge(stats,(steps=1,)),clip,0.5)
    @test result.strayed && result.lost && !result.recovered && result.failed
    @test result.first_stray_cause == :tilt && result.max_tilt_error == 2
    @test result.crossed_all && !result.crossed_all_on_feet && result.roll_steps == 0
    q[3] = 0.1
    SVM._deviation!(d,clip,2,5,q,zeros(35),0.25,0.8,1.0)
    @test d.first_stray == 1 && d.first_stray_cause == :tilt

    # Angle wrap at pi and horizontal velocity, independent of vertical speed.
    d = SVM._Deviation()
    yaw = π-0.1
    positions[4:7,5] .= (cos(yaw/2),0,0,sin(yaw/2))
    q = positions[:,5]
    q[7] *= -1
    SVM._deviation!(d,clip,1,5,q,[3,4,100],0.25,0.8,1.0)
    @test d.heading_sum ≈ 0.2 && d.velocity_sum == 5

    # A lagging robot on a moving stretch must not advance by the clock.
    tables = (commander=(window=0.5,reach=2,slow=0.25,moving=0.5,stride=0.1,
            turned=0.17,gain=1.0,approach=0.52,engage=0.26,release=0.08,smooth=0.0,
            lead=0.0,trail=0.0),left_of=[0,1],right_of=[0,1])
    meta = (control_dt=0.1,command_turn_rate=[0,0])
    route = (name="moving",frames=5,path_mm=[0,0,repeat([1000,0],4)...],
             heading_e4=zeros(Int,5),commands=[(1,5)],obstacles=[])
    c = Commander(tables,meta,route)
    @test SVM._reference_frame!(c,0,positions[:,1]) == 1
    @test SVM._reference_frame!(c,1,positions[:,1]) == 1
    @test SVM._reference_frame!(c,2,positions[:,5]) == 3
    @test SVM._reference_frame!(c,3,positions[:,5]) == 5

    # Scores use the original positions and headings, without course-specific
    # guidance. The web path keeps its integer millimetres and 1e-4 rad units.
    positions[1,1] = 0.00042
    full = merge(route,(;positions))
    @test Commander(tables,meta,full).path[1][1] == 0
    @test_throws ArgumentError Commander(tables,meta,route;web_demo=false)
    roll = merge(full,(name=SVM.ROLL_CLIMB_COURSE,))
    exact = Commander(tables,meta,roll;web_demo=false)
    @test isnothing(exact.guide)
    @test exact.path[1][1] == positions[1,1]
    @test exact.heading[5] ≈ yaw
end

@testset "Batched world and relative tracking" begin
    # One tracked root and a hinge at +1 m: the hinge changes orientation
    # only. These analytic poses separate a yaw error from a height error.
    skeleton = SVM.DifferentiableSkeleton(parents=[0,1],body_positions=[0 1;0 0;0 0],
        body_quaternions=[1 1;0 0;0 0;0 0],joint_bodies=[2],
        joint_positions=zeros(3,1),joint_axes=reshape([0,0,1],3,1))
    task = SVM.GenCoordTask(1;skeleton)
    reference = [0f0,0,1,1,0,0,0,0]
    positions = hcat(reference,reference)
    positions[1,2] = 3
    turned = [0f0,0,1,0,0,0,1,0.5]  # root fixed, hinge now at -1
    raised = [3f0,0,2,1,0,0,0,-0.25]
    trace = (poses=[turned,raised,reference],frames=[1,2,2])
    expected = (body_global_error=5/3,body_local_error=1/3,joint_error=0.25)
    for batch in (1,2,64)
        scored = SVM._tracking_errors(task,positions,trace,batch)
        @test collect(values(scored)) ≈ collect(values(expected)) atol=1e-6
    end
    single = (poses=[reference],frames=[1])
    @test all(iszero,SVM._tracking_errors(task,positions,single,1))
end

if isfile(joinpath(SVM.asset_root(),"model.mjb"))
    @testset "Diagnose and compare seeded G1 replays" begin
        tables = load_tables()
        p = Player()
        try
            course = first(tables.courses)
            @test_throws ArgumentError diagnose!(p,tables,course)
            q,v = Float64.(course.qpos),Float64.(course.qvel)
            n = 5
            clip = (name="stationary",frames=n,qpos=q,qvel=v,boxes=course.boxes,
                    commands=[(0,n)],path_mm=zeros(Int,2n),heading_e4=zeros(Int,n),
                    positions=repeat(q,1,n),velocities=repeat(v,1,n),
                    var"end"=q[1:3],obstacles=[])
            @test_throws ArgumentError diagnose!(p,tables,clip;anchor_tilt=-1)
            @test_throws ArgumentError diagnose!(p,tables,clip;goal_radius=Inf)
            @test_throws DimensionMismatch diagnose!(p,tables,merge(clip,(frames=n+1,)))
            calls = Int[]
            record(t,cmd,a,q,v) = push!(calls,t)
            pair = compare_policies!(p,p,tables,clip;mode=:clock,seed=11,record)
            @test calls == repeat(1:n-1,2)
            @test pair.baseline == pair.candidate && all(iszero,pair.delta)
            @test pair.baseline.reference_frame == n && pair.baseline.finished
            @test !hasproperty(pair.baseline,:joint_error)
            @test_throws ArgumentError diagnose!(p,tables,clip;tracking=true,tracking_batch=0)
            tracked = compare_policies!(p,p,tables,clip;mode=:clock,seed=11,
                                        tracking=true,tracking_batch=3)
            @test tracked.baseline == tracked.candidate && all(iszero,tracked.delta)
            @test all(k -> tracked.baseline[k] == pair.baseline[k],keys(pair.baseline))
            @test all(k -> isfinite(tracked.baseline[k]) && tracked.baseline[k] > 0,
                      (:body_global_error,:body_local_error,:joint_error))
            timed = diagnose!(p,tables,clip)
            @test timed.finished && timed.steps == n-2 && timed.reference_frame == n
            single = merge(clip,(frames=1,commands=[(0,1)],positions=reshape(q,:,1),
                                 velocities=reshape(v,:,1)))
            empty = diagnose!(p,tables,single;mode=:clock)
            @test empty.finished && empty.steps == 0 && empty.lowest == q[3]
        finally
            close(p)
        end
    end
end
