using Test
using LinearAlgebra
# Loading the scalar APIs first must preserve their public types.
include(joinpath(@__DIR__,"..","src","ParallelAnkle.jl"))
include(joinpath(@__DIR__,"..","..","traj","traj_final.jl"))
include(joinpath(@__DIR__,"..","src","PlannedAnkle.jl"))
using .PlannedAnkle
const Traj=JuliaFunTraj
const Ankle=ParallelAnkle

# Independent scalar polynomial integration, including a zero-jerk
# continuation if a shorter profile finishes before the segment.
function scalar_sample(start, profile, time)
    p,v,a=start
    remaining=time
    for (duration,jerk) in zip(profile.times,profile.jerks)
        remaining<=0 && break
        h=min(remaining,duration)
        p,v,a=p+v*h+a*h^2/2+jerk*h^3/6,v+a*h+jerk*h^2/2,a+jerk*h
        remaining-=h
    end
    if remaining>0
        h=remaining
        p,v,a=p+v*h+a*h^2/2,v+a*h,a
    end
    return [p,v,a]
end

@testset "Planned ankle scalar integration and closure" begin
    @test PlannedAnkle.ParallelAnkle===Ankle
    @test PlannedAnkle.JuliaFunTraj===Traj
    initial=[0.,0.]
    waypoints=[0.12 -0.08 0.0;0.06 -0.05 0.0]
    saved=copy(waypoints)
    limits=[Traj.Limits(0.4,-0.4,0.8,-0.8,4.,-4.) for _ in 1:2]
    result=plan_ankle_trajectory(initial,waypoints;limits,dt=0.04,
                                 ankle_options=(max_motor_step=0.2,))
    @test result.success && result.status==:ok
    @test result.failure===nothing
    @test all(result.frame_valid)
    @test result.frame_valid==result.ankle.valid
    @test length(result.segments)==3
    @test size(result.positions)==(2,length(result.times))
    @test size(result.velocities)==size(result.accelerations)==size(result.positions)
    @test size(result.ankle.motor_positions)==size(result.positions)
    @test size(result.ankle.motor_velocities)==size(result.positions)
    @test size(result.ankle.transmissions)==(2,2,length(result.times))
    @test first(result.times)==0
    @test all(>(0),diff(result.times))
    @test maximum(diff(result.times)) <= 0.04+1e-12
    @test result.positions[:,1] ≈ initial atol=1e-12
    @test result.positions[:,end] ≈ waypoints[:,end] atol=1e-8
    @test waypoints==saved && initial==[0.,0.]

    starts=[[initial[i],0.,0.] for i in 1:2]
    cursor=0.0
    for (segment_index,segment) in enumerate(result.segments)
        @test isfinite(segment.duration)
        @test all(axis->axis.feasible,segment.trajectories)
        for axis in 1:2
            tr=segment.trajectories[axis]
            @test [tr.knots[1].p,tr.knots[1].v,tr.knots[1].a] ≈ starts[axis] atol=1e-8
            @test Traj.within_limits(tr,limits[axis];tol=1e-7)
            @test result.waypoint_durations[axis,segment_index] ≈
                  Traj.profile_duration(tr.profile) atol=1e-12
        end
        indices=findall(t -> cursor-1e-12 <= t <= cursor+segment.duration+1e-12,result.times)
        @test !isempty(indices)
        for i in indices, axis in 1:2
            local_time=clamp(result.times[i]-cursor,0.,segment.duration)
            expected=scalar_sample(starts[axis],segment.trajectories[axis].profile,local_time)
            actual=[result.positions[axis,i],result.velocities[axis,i],result.accelerations[axis,i]]
            @test actual ≈ expected atol=1e-8 rtol=1e-8
        end
        for axis in 1:2
            starts[axis]=scalar_sample(starts[axis],segment.trajectories[axis].profile,segment.duration)
            @test starts[axis] ≈ [waypoints[axis,segment_index],0.,0.] atol=1e-8
        end
        cursor+=segment.duration
        @test any(t -> abs(t-cursor)<1e-12,result.times)
    end
    @test last(result.times) ≈ cursor atol=1e-12

    g=Ankle.g1_geometry()
    seed=[0.,0.]
    for i in eachindex(result.times)
        q=result.positions[:,i]; m=Ankle.inverse_kinematics(g,q;seed)
        @test result.ankle.motor_positions[:,i] ≈ m atol=1e-12
        @test maximum(abs,Ankle.residual(g,q,m)) < 1e-12
        @test result.ankle.rod_errors[:,i] ≈ Ankle.residual(g,q,m) atol=1e-15
        @test result.ankle.motor_velocities[:,i] ≈
              Ankle.transmission(g,q,m)*result.velocities[:,i] atol=1e-12
        @test result.ankle.transmissions[:,:,i] ≈ Ankle.transmission(g,q,m) atol=1e-12
        @test result.ankle.diagnostics[i].status==:ok
        seed=m
    end
end

@testset "Moving endpoint and stationary planned ankle" begin
    waypoints=reshape([0.1,0.05],2,1)
    terminal_v=reshape([0.03,0.01],2,1)
    result=plan_ankle_trajectory([0.,0.],waypoints;waypoint_velocities=terminal_v,
                                 sync_mode=Traj.SyncLimits,dt=0.05)
    @test result.success
    @test result.positions[:,end] ≈ waypoints[:,1] atol=1e-7
    @test result.velocities[:,end] ≈ terminal_v[:,1] atol=1e-7
    @test result.ankle.motor_velocities[:,end] ≈
          Ankle.transmission(Ankle.g1_geometry(),result.positions[:,end])*
          terminal_v[:,1] atol=1e-6

    stationary=plan_ankle_trajectory([0.,0.],zeros(2,2))
    @test stationary.success
    @test stationary.times==[0.]
    @test size(stationary.positions)==(2,1)
    @test all(iszero,stationary.velocities)
    @test all(stationary.frame_valid)
end

@testset "Planned ankle failure witnesses" begin
    # A feasible joint plan can leave the mechanism's reachable region.
    unreachable=plan_ankle_trajectory([0.,0.],reshape([1.,0.],2,1);dt=0.1)
    @test !unreachable.success
    @test unreachable.status==:ankle_invalid
    @test all(segment->isfinite(segment.duration),unreachable.segments)
    @test unreachable.ankle!==nothing
    @test any(!,unreachable.frame_valid)
    @test unreachable.failure.stage==:ankle
    @test !unreachable.frame_valid[unreachable.failure.frame]
    @test any(d->d.status==:unreachable,unreachable.ankle.diagnostics)
    @test all(isnan,unreachable.ankle.motor_velocities[:,.!unreachable.frame_valid])

    unattainable=plan_ankle_trajectory([0.,0.],reshape([0.1,0.],2,1);
        waypoint_velocities=reshape([2.,0.],2,1))
    @test !unattainable.success
    @test unattainable.status==:planning_failed
    @test unattainable.ankle===nothing
    @test any(segment -> !isfinite(segment.duration) ||
              any(axis -> !axis.feasible,segment.trajectories),unattainable.segments)
    @test isempty(unattainable.times)

    # No acceleration authority cannot reach a displaced rest waypoint.
    blocked=[Traj.Limits(0.,0.,0.,0.,1.,-1.) for _ in 1:2]
    failed=plan_ankle_trajectory([0.,0.],reshape([0.1,0.],2,1);limits=blocked)
    @test !failed.success
    @test failed.status==:planning_failed
    @test failed.failure.stage==:planning
    @test failed.failure.segment==1
    @test isempty(failed.times) && isempty(failed.frame_valid)
    @test size(failed.positions)==(2,0)
    @test failed.ankle===nothing
    @test any(segment -> !isfinite(segment.duration) ||
              any(i -> !Traj.within_limits(segment.trajectories[i],blocked[i];tol=0),1:2),
              failed.segments)

    # A planner's brake-from-outside-limits mode must not make this bridge
    # report a plan as valid under the requested joint velocity box.
    outside=plan_ankle_trajectory([0.,0.],reshape([0.1,0.],2,1);
                                  initial_velocity=[0.6,0.])
    @test !outside.success
    @test outside.status==:planning_failed
    @test outside.ankle===nothing
end

@testset "Planned ankle input and output options" begin
    q=zeros(2); waypoints=reshape([0.1,0.05],2,1)
    @test_throws ArgumentError plan_ankle_trajectory(zeros(3),waypoints)
    @test_throws ArgumentError plan_ankle_trajectory(q,zeros(3,2))
    @test_throws ArgumentError plan_ankle_trajectory(q,zeros(2,0))
    @test_throws ArgumentError plan_ankle_trajectory(q,fill(NaN,2,1))
    @test_throws ArgumentError plan_ankle_trajectory(q,waypoints;waypoint_velocities=zeros(1,2))
    @test_throws ArgumentError plan_ankle_trajectory(q,waypoints;initial_velocity=[Inf,0.])
    @test_throws ArgumentError plan_ankle_trajectory(q,waypoints;limits=[])
    for dt in (0.,-1.,NaN,Inf,true)
        @test_throws ArgumentError plan_ankle_trajectory(q,waypoints;dt)
    end
    for max_samples in (0,-1,true)
        @test_throws ArgumentError plan_ankle_trajectory(q,waypoints;max_samples)
    end
    @test_throws ArgumentError plan_ankle_trajectory(q,waypoints;dt=1e-20,max_samples=100)
    @test_throws ArgumentError plan_ankle_trajectory(q,waypoints;
                                                     ankle_options=(ankle_velocities=zeros(2,1),))
    compact=plan_ankle_trajectory(q,waypoints;ankle_options=(include_transmission=false,))
    @test compact.success
    @test compact.ankle.transmissions===nothing
    @test compact.ankle.motor_velocities!==nothing
end
