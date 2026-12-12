# Included after loading JuliaFunTraj. May also be run against an isolated module.
using Test
using .JuliaFunTraj

function axis_sync_fixture(;p=[1.,3.], v=[0.25,0.], a=[0.,0.])
    n=length(p)
    waypoints=zeros(n,5,1)
    waypoints[:,1,1]=p; waypoints[:,2,1]=v; waypoints[:,3,1]=a
    return zeros(n,3),waypoints,ones(n,1),-ones(n,1),ones(n,1),-ones(n,1),ones(n,1),-ones(n,1)
end

@testset "TOPICO synchronization flags stay per axis" begin
    args=axis_sync_fixture()
    results,durations,_=topico(args...;b_sync_W=reshape([false,true],2,1),ts_rollout=0)
    @test isfinite(results[1].duration)
    @test all(tr->tr.feasible,results[1].trajectories)
    @test durations[1,1] ≈ durations[2,1] atol=1e-5
    @test results[1].trajectories[1].knots[end].p ≈ 1. atol=1e-5
    @test results[1].trajectories[1].knots[end].v ≈ 0.25 atol=1e-5
    # Disabling catch-up on the first axis must preserve its own optimal time.
    results,durations,_=topico(args...;b_catch_up=reshape([false,true],2,1),ts_rollout=0)
    base=solve_totg(PVA(0.,0.,0.),PVA(1.,0.25,0.),Limits(1.,-1.,1.,-1.,1.,-1.))
    @test isfinite(results[1].duration)
    @test durations[1,1] ≈ profile_duration(base.profile) atol=1e-8
    @test durations[1,1] < durations[2,1]-0.1

    # The other axis must not enable disabled scaling or waiting on a moving goal.
    off=reshape([false,true],2,1)
    failed,_,_=topico(args...;b_sync_V=off,b_sync_A=off,b_sync_J=off,ts_rollout=0)
    @test !isfinite(failed[1].duration)
end

@testset "TOPICO flag and waypoint validation" begin
    args=axis_sync_fixture()
    for key in (:b_catch_up,:b_sync_V,:b_sync_A,:b_sync_J,:b_sync_W)
        for flags in (trues(1,1),fill(2,2,1),fill(NaN,2,1),fill("yes",2,1))
            @test_throws ArgumentError topico(args...;ts_rollout=0,NamedTuple{(key,)}((flags,))...)
        end
    end
    short=(args[1],args[2][:,1:4,:],args[3:end]...)
    @test_throws ArgumentError topico(short...;ts_rollout=0)
end

@testset "Mixed phase and independent synchronization" begin
    starts=[PVA(0.,0.,0.) for _ in 1:4]
    goals=[PVA(x,0.,0.) for x in (1.,2.,4.,0.1)]
    limits=[Limits(1.,-1.,1.,-1.,1.,-1.) for _ in 1:4]
    result=synchronize_axes(starts,goals,limits;sync=[true,true,true,false],
                            sync_mode=[SyncPhase,SyncPhase,SyncLimits,SyncWait])
    @test isfinite(result.duration)
    @test all(tr->tr.feasible,result.trajectories)
    @test profile_duration(result.trajectories[4].profile) < result.duration-0.1
    for t in range(0,result.duration;length=13)
        states=JuliaFunTraj.evaluate_at_time(zeros(4),zeros(4),zeros(4),
            [tr.profile.times for tr in result.trajectories],
            [tr.profile.jerks for tr in result.trajectories],fill(t,4))
        @test states[1][1] ≈ states[1][2]/2 atol=1e-6
    end
    @test_throws ArgumentError synchronize_axes(starts,goals,limits;sync=[true])
    @test_throws ArgumentError synchronize_axes(starts,goals,limits;sync_v=[1,2,1,1])
    @test_throws ArgumentError synchronize_axes(starts,goals,limits;sync_mode=[SyncPhase])
end

@testset "Independent short axes retain continuation limit audit" begin
    args=axis_sync_fixture(p=[0.2,10.],v=[0.,0.],a=[0.5,0.])
    result,_,samples=topico(args...;b_catch_up=reshape([false,true],2,1))
    @test !isfinite(result[1].duration)
    @test !result[1].trajectories[1].feasible
    @test samples === nothing
end
