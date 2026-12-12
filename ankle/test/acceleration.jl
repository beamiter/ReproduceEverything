@testset "Motor acceleration from the second rod derivative" begin
    g=g1_geometry()
    for p in (-0.55,-0.15,0.,0.2,0.29), r in (-0.16,-0.04,0.,0.17),
        (v,a) in (([0.24,-0.18],[0.1,0.21]),([0.3,0.2],zeros(2)),(zeros(2),[-0.5,0.33]))
        q=[p,r]
        m=inverse_kinematics(g,q)
        actual=motor_acceleration(g,q,v,a;motors=m)
        # Differentiate the selected branch of IK along the quadratic
        # ankle path, independently of transmission and its derivatives.
        ik(t)=inverse_kinematics(g,q+t*v+(t^2/2)*a;seed=m)
        h=0.002
        numeric=(-ik(2h)+16ik(h)-30m+16ik(-h)-ik(-2h))/(12h^2)
        @test actual ≈ numeric atol=2e-8
        @test actual == motor_acceleration(g,q,v,a)
        if iszero(v)
            @test actual ≈ transmission(g,q,m)*a atol=1e-13
        else
            @test actual ≈ transmission(g,q,m)*a+motor_acceleration(g,q,v,zeros(2)) atol=1e-13
        end
        @test motor_acceleration(g,q,-v,a) ≈ actual atol=1e-13
    end
    q=[0.2,-0.12]
    v=[0.3,0.25]
    @test norm(motor_acceleration(g,q,v,zeros(2))) > 1e-3
    @test motor_acceleration(g,q,(1,0),(0,1)) ≈ motor_acceleration(g,q,[1.,0.],[0.,1.])
    @test_throws ArgumentError motor_acceleration(g,q,v,zeros(2);motors=zeros(2))
    @test_throws ArgumentError motor_acceleration(g,q,[Inf,0.],zeros(2))
    @test_throws ArgumentError motor_acceleration(g,q,zeros(2),[NaN,0.])
    @test_throws ArgumentError motor_acceleration(g,q,zeros(2),[true,false])
    @test_throws ArgumentError motor_acceleration(g,q,[1e200,0.],zeros(2))
    @test forward_kinematics(g,inverse_kinematics(g,q);seed=(0.21,-0.11)) ≈ q atol=1e-7
end

@testset "Sampled derivatives, per-motor limits and restarts" begin
    g=g1_geometry()
    t=[0.,0.1,0.3,0.7]
    q=[0. 0.15 0.07 -0.08; 0. -0.08 0.05 0.]
    v=[0. 0.4 0. 0.; 0. 0.24 0. 0.]
    a=[0. -0.12 0. 0.; 0. 0.36 0. 0.]
    saved=copy(a)
    analyze(;kwargs...)=analyze_trajectory(g,t,q;ankle_velocities=v,ankle_accelerations=a,kwargs...)
    plan=analyze()
    @test all(plan.valid)
    @test size(plan.motor_accelerations)==(2,length(t))
    @test a==saved
    @test analyze_trajectory(g,t,q;ankle_velocities=v).motor_accelerations===nothing
    @test analyze(;include_transmission=false).motor_accelerations==plan.motor_accelerations
    for i in eachindex(t)
        m=plan.motor_positions[:,i]
        @test plan.motor_accelerations[:,i] ≈ motor_acceleration(g,q[:,i],v[:,i],a[:,i];motors=m)
        @test plan.diagnostics[i].motor_speed_ok && plan.diagnostics[i].motor_acceleration_ok
        @test plan.diagnostics[i].transmission_condition ≈ cond(plan.transmissions[:,:,i]) rtol=1e-13
    end
    speed=abs.(plan.motor_velocities[:,2])
    accel=abs.(plan.motor_accelerations[:,2])
    @test all(analyze(;max_motor_speed=speed,max_motor_acceleration=Tuple(accel)).valid)
    for motor in 1:2
        smax=fill(Inf,2)
        amax=fill(Inf,2)
        smax[motor]=prevfloat(speed[motor])
        amax[motor]=prevfloat(accel[motor])
        fast=analyze(;max_motor_speed=smax)
        hard=analyze(;max_motor_acceleration=amax)
        @test fast.diagnostics[2].status==:motor_speed_limit
        @test !fast.diagnostics[2].motor_speed_ok && ismissing(fast.diagnostics[2].motor_acceleration_ok)
        @test hard.diagnostics[2].status==:motor_acceleration_limit
        @test hard.diagnostics[2].motor_speed_ok && !hard.diagnostics[2].motor_acceleration_ok
        for bad in (fast,hard)
            @test bad.valid==[true,false,true,true]
            @test bad.diagnostics[3].seed_source==:restart
            @test all(isnan,bad.motor_velocities[:,2])
            @test all(isnan,bad.motor_accelerations[:,2])
            @test all(isnan,bad.transmissions[:,:,2])
            @test all(isfinite,bad.motor_positions[:,2])
        end
    end
    jumped=analyze(;max_motor_step=0.01)
    @test jumped.diagnostics[2].status==:branch_jump
    @test all(isnan,jumped.motor_accelerations[:,2])
    overflow=analyze_trajectory(g,[0.],zeros(2,1);
        ankle_velocities=fill(1e200,2,1),ankle_accelerations=zeros(2,1))
    @test overflow.diagnostics[1].status==:acceleration_overflow
    @test all(isnan,overflow.motor_accelerations) && !overflow.valid[1]
    @test_throws ArgumentError analyze_trajectory(g,t,q;ankle_accelerations=a)
    @test_throws ArgumentError analyze_trajectory(g,t,q;max_motor_speed=1.)
    @test_throws ArgumentError analyze_trajectory(g,t,q;ankle_velocities=v,max_motor_acceleration=(1.,Inf))
    for bound in (-1.,NaN,true,[0.],[1.,2.,3.],(1.,-1.),(1.,NaN),big"1e500")
        @test_throws ArgumentError analyze(;max_motor_speed=bound)
        @test_throws ArgumentError analyze(;max_motor_acceleration=bound)
    end
    for bad in (trues(2,4),fill(Inf,2,4),zeros(4,2),zeros(2,3))
        @test_throws ArgumentError analyze_trajectory(g,t,q;ankle_velocities=v,ankle_accelerations=bad)
    end
end

@testset "Scaled conditioning and finite winding choice" begin
    for scale in (1e-200,1.,1e200), delta in (0.,1e-11,0.1,1.,10.)
        mat=scale*[1. 1.; 2. 2.0+delta]
        rows=((mat[1,1],mat[1,2]),(mat[2,1],mat[2,2]))
        @test ParallelAnkle._reciprocal_condition(rows) ≈ inv(cond(mat)) atol=5e-16
    end
    @test ParallelAnkle._reciprocal_condition(((0.,0.),(0.,0.)))==0
    g=g1_geometry()
    # A wide range must not allocate a list of every feasible winding.
    wide=Geometry(g.pitch_origin,g.roll_offset,g.foot_sites,g.motors,g.crank_sites,
                  g.crank_rotation,g.lengths,[-1e12 1e12;-1e12 1e12])
    q=[0.05,0.1]
    seed=[6pi,-10pi]
    @test inverse_kinematics(wide,q;seed) ≈ inverse_kinematics(g,q)+seed atol=1e-12
    @test maximum(abs,residual(g,q,inverse_kinematics(wide,q;seed))) < 1e-12
end
