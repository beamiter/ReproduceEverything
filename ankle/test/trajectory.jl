@testset "Sampled ankle trajectory scalar agreement" begin
    g=g1_geometry()
    times=[0.,0.02,0.1,0.23]
    q=hcat(([0.1sin(2t),0.08cos(3t)] for t in times)...)
    v=hcat(([0.2cos(2t),-0.24sin(3t)] for t in times)...)
    saved_q=copy(q); saved_v=copy(v); saved_t=copy(times)
    result=analyze_trajectory(g,times,q;ankle_velocities=v)
    @test all(result.valid)
    @test size(result.motor_positions)==(2,4)
    @test size(result.transmissions)==(2,2,4)
    @test size(result.motor_velocities)==(2,4)
    @test result.times==times && result.ankle_positions==q
    previous=[0.,0.]
    for i in eachindex(times)
        scalar=inverse_kinematics(g,q[:,i];seed=previous)
        @test result.motor_positions[:,i] ≈ scalar atol=1e-12
        @test result.rod_errors[:,i] ≈ residual(g,q[:,i],scalar) atol=1e-15
        @test maximum(abs,result.rod_errors[:,i]) < 1e-12
        jac=transmission(g,q[:,i],scalar)
        @test result.transmissions[:,:,i] ≈ jac atol=1e-12
        @test result.motor_velocities[:,i] ≈ jac*v[:,i] atol=1e-12
        # An independent directional difference of IK also checks the
        # direction and units of the mapped motor velocity.
        h=1e-6
        numeric=(inverse_kinematics(g,q[:,i]+h*v[:,i];seed=scalar)-
                 inverse_kinematics(g,q[:,i]-h*v[:,i];seed=scalar))/(2h)
        @test result.motor_velocities[:,i] ≈ numeric atol=1e-7
        @test result.diagnostics[i].seed_source==(i==1 ? :initial : :previous)
        @test result.diagnostics[i].motor_limits_ok
        @test result.diagnostics[i].mechanical_limits_ok
        @test isfinite(result.diagnostics[i].transmission_condition)
        previous=scalar
    end
    @test q==saved_q && v==saved_v && times==saved_t
    result.ankle_positions[1,1]=99
    result.times[1]=99
    @test q==saved_q && times==saved_t

    positions_only=analyze_trajectory(g,times,q;include_transmission=false)
    @test positions_only.transmissions===nothing
    @test positions_only.motor_velocities===nothing
    @test all(positions_only.valid)
    velocity_only=analyze_trajectory(g,times,q;include_transmission=false,ankle_velocities=v)
    @test velocity_only.transmissions===nothing
    @test velocity_only.motor_velocities ≈ result.motor_velocities

    # A wider legal range admits winding branches. Do not wrap each frame
    # back to the default zero-angle branch.
    wide=Geometry(g.pitch_origin,g.roll_offset,g.foot_sites,g.motors,g.crank_sites,
                  g.crank_rotation,g.lengths,[-4pi 4pi;-4pi 4pi])
    initial=[2pi,2pi]
    wound=analyze_trajectory(wide,times,q;seed=initial)
    @test all(wound.valid)
    @test all(>(pi),wound.motor_positions)
    previous=copy(initial)
    for i in eachindex(times)
        expected=inverse_kinematics(wide,q[:,i];seed=previous)
        @test wound.motor_positions[:,i] ≈ expected atol=1e-12
        previous=expected
    end
    @test initial==[2pi,2pi]
end

@testset "Trajectory failure diagnostics and restart" begin
    g=g1_geometry()
    times=collect(0.:3.)
    q=[0. 1. 0. 0.01;0. 0. 0. 0.01]
    result=analyze_trajectory(g,times,q;ankle_velocities=ones(2,4))
    @test result.valid==[true,false,true,true]
    @test [d.status for d in result.diagnostics]==[:ok,:unreachable,:ok,:ok]
    @test [d.seed_source for d in result.diagnostics]==[:initial,:previous,:restart,:previous]
    @test ismissing(result.diagnostics[2].motor_limits_ok)
    @test !isempty(result.diagnostics[2].message)
    @test all(isnan,result.motor_positions[:,2])
    @test all(isnan,result.rod_errors[:,2])
    @test all(isnan,result.transmissions[:,:,2])
    @test all(isnan,result.motor_velocities[:,2])
    @test result.motor_positions[:,3] ≈ inverse_kinematics(g,q[:,3]) atol=1e-12

    limited=Geometry(g.pitch_origin,g.roll_offset,g.foot_sites,g.motors,g.crank_sites,
                     g.crank_rotation,g.lengths,zeros(2,2))
    result=analyze_trajectory(limited,[0.],zeros(2,1);ankle_velocities=ones(2,1))
    @test !result.valid[1]
    @test result.diagnostics[1].status==:motor_limit
    @test result.diagnostics[1].motor_limits_ok===false
    @test all(isfinite,result.motor_positions)
    @test maximum(abs,result.rod_errors) < 1e-12
    @test all(isnan,result.transmissions)
    @test all(isnan,result.motor_velocities)
    @test_throws DomainError inverse_kinematics(limited,[0.,0.])
    @test result.motor_positions[:,1] ≈ inverse_kinematics(limited,[0.,0.];enforce_limits=false)

    result=analyze_trajectory(g,[0.,1.,2.],[0. 0. 0.;0. .5 0.])
    @test result.valid==[true,false,true]
    @test result.diagnostics[2].status==:mechanical_limit
    @test result.diagnostics[2].motor_limits_ok===true
    @test !result.diagnostics[2].mechanical_limits_ok
    @test all(isfinite,result.motor_positions[:,2])
    @test result.diagnostics[3].seed_source==:restart

    result=analyze_trajectory(g,[0.,1.,2.],[0. .1 0.;0. .05 0.];max_motor_step=0.01)
    @test result.valid==[true,false,true]
    @test result.diagnostics[2].status==:branch_jump
    @test result.diagnostics[2].motor_change > 0.01
    @test result.diagnostics[3].seed_source==:restart
    @test all(isnan,result.transmissions[:,:,2])
    jac=transmission(g,[0.,0.])
    overflowing=reshape(sign.(jac[1,:])*floatmax(Float64),2,1)
    result=analyze_trajectory(g,[0.],zeros(2,1);ankle_velocities=overflowing)
    @test result.diagnostics[1].status==:velocity_overflow
    @test !result.valid[1]
    @test all(isnan,result.motor_velocities)
    @test all(isnan,result.transmissions)

end

@testset "Trajectory singular transmission" begin
    # At zero posture each rod is tangent to its crank circle, so IK closes
    # while the motor constraint derivative vanishes.
    tangent=Geometry(zeros(3),zeros(3),[0. 0.;2. 2.;0. 0.],zeros(3,2),
                     [0. 0.;1. 1.;0. 0.],Matrix{Float64}(I,3,3),ones(2),
                     [-pi pi;-pi pi])
    q=zeros(2,2)
    result=analyze_trajectory(tangent,[0.,1.],q;ankle_velocities=ones(2,2))
    @test all(.!result.valid)
    @test all(d->d.status==:singular,result.diagnostics)
    @test result.diagnostics[2].seed_source==:restart
    @test all(isfinite,result.motor_positions)
    @test maximum(abs,result.rod_errors) < 1e-12
    @test all(isnan,result.transmissions)
    @test all(isnan,result.motor_velocities)
    @test all(d->isinf(d.transmission_condition),result.diagnostics)
    @test_throws DomainError transmission(tangent,[0.,0.],result.motor_positions[:,1])

    # An aggressive caller-selected conditioning threshold must diagnose
    # the frame even when matrix storage is disabled.
    conditioned=analyze_trajectory(g1_geometry(),[0.],zeros(2,1);
                                  include_transmission=false,singularity_tolerance=0.9)
    @test conditioned.diagnostics[1].status==:singular
    @test !conditioned.valid[1]
    @test conditioned.transmissions===nothing
end

@testset "Trajectory input conventions" begin
    g=g1_geometry(); q=zeros(2,3); t=[0.,1.,2.]
    @test_throws ArgumentError analyze_trajectory(g,t,permutedims(q))
    @test_throws ArgumentError analyze_trajectory(g,t,zeros(2,2))
    @test_throws ArgumentError analyze_trajectory(g,Float64[],zeros(2,0))
    for times in ([0.,0.,1.],[0.,2.,1.],[0.,NaN,2.],[0.,Inf,2.],[false,true,true])
        @test_throws ArgumentError analyze_trajectory(g,times,q)
    end
    for angles in (fill(NaN,2,3),fill(Inf,2,3),trues(2,3))
        @test_throws ArgumentError analyze_trajectory(g,t,angles)
    end
    for v in (zeros(3,2),zeros(2,2),zeros(6),fill(Inf,2,3),trues(2,3))
        @test_throws ArgumentError analyze_trajectory(g,t,q;ankle_velocities=v)
    end
    for seed in ([0.],[NaN,0.],[true,false])
        @test_throws ArgumentError analyze_trajectory(g,t,q;seed)
    end
    for max_motor_step in (0.,-1.,NaN,true)
        @test_throws ArgumentError analyze_trajectory(g,t,q;max_motor_step)
    end
    for singularity_tolerance in (0.,-1.,1.,NaN,Inf,true)
        @test_throws ArgumentError analyze_trajectory(g,t,q;singularity_tolerance)
    end
    @test_throws ArgumentError analyze_trajectory(g,BigInt[2^60,2^60+1,2^60+2],q)
    @test_throws ArgumentError analyze_trajectory(g,t,fill(big"1e400",2,3))
    @test_throws ArgumentError analyze_trajectory(g,t,q;ankle_velocities=fill(big"1e400",2,3))
    @test_throws ArgumentError analyze_trajectory(g,t,q;seed=[big"1e400",big"0"])
end
