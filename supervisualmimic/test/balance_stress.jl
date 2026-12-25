module StressCLI
include("../scripts/balance_stress.jl")

# Deterministic test double for the command schedule and segment accounting.
# Geometry and real MuJoCo heights are tested separately in balance_eval.jl.
mutable struct FakeSim
    meta::NamedTuple
    step::Int
    moving::Int
    stall_after::Int
    fall_at::Int
    walking::Bool
end
struct FakePlayer
    sim::FakeSim
end
FakePlayer(;stall_after=typemax(Int),fall_at=0) =
    FakePlayer(FakeSim((control_dt=0.02,),0,0,stall_after,fall_at,false))
function SuperVisualMimic.reset!(p::FakePlayer,start;seed)
    p.sim.step = p.sim.moving = 0
    p.sim.walking = false
end
function SuperVisualMimic.step!(p::FakePlayer,command)
    s = p.sim
    s.step += 1
    s.walking = command == 1 && s.moving < s.stall_after
    s.moving += s.walking
end
function SuperVisualMimic.sim_state(s::FakeSim)
    q = [0.005s.moving,0.,s.step == s.fall_at ? 0.1 : 0.8,1.,0.,0.,0.]
    q,[s.walking ? 0.25 : 0.0,0.]
end
function foot_samples(s::FakeSim,heading)
    m = s.moving
    foot(t) = (x=fld(t,20)*0.1,gap=s.walking && mod(t,20)>=15 ? 0.025 : 0.0)
    foot(m),foot(m+10)
end
end

@testset "Standing, starting and restarting stress schedules" begin
    b = StressCLI
    start = (qpos=[0.,0.,0.8,1.,0.,0.,0.],qvel=zeros(35),boxes=[])
    @test b.stress_start(start,0.2,(0.,1.)).qvel[1:2] == [-0.2,0.]
    @test b.stress_start(start,-0.2,(1.,0.)).qvel[1:2] == [0.,-0.2]
    @test iszero(start.qvel)
    @test b.stress_pass(250,0.5,4,0.25,0.2)
    @test !b.stress_pass(250,0.5,4,0.26,0.2)
    @test b.stress_pass(1000,2.0,16,0.,0.)
    @test !b.stress_pass(1000,2.0,15,0.,0.)
    @test !b.stress_pass(1000,1.9,16,0.,0.)
    @test_throws ArgumentError b.balance_stress("","",0)
    for (mode,steps) in ((:direct,350),(:restart,750),(:long,1150),(:left,350),(:right,350))
        row = b.stress_trial!(b.FakePlayer(),start,mode,1)
        @test row.passed && isnothing(row.fall) && row.steps == steps
        @test length(row.segments) == (mode == :restart ? 2 : 1)
        @test all(r->r.passed && r.forward ≈ r.duration*0.005,row.segments)
    end
    # Passing only the first leg cannot rescue a failed restart.
    stalled = b.stress_trial!(b.FakePlayer(stall_after=250),start,:restart,1)
    @test !stalled.passed && stalled.segments[1].passed && !stalled.segments[2].passed
    fallen = b.stress_trial!(b.FakePlayer(fall_at=20),start,:long,1)
    @test !fallen.passed && fallen.fall == 20 && isempty(fallen.segments)
end
