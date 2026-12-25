module BalanceCLI
include("../scripts/balance_eval.jl")
end

@testset "Flat balance and alternating footfalls" begin
    b = BalanceCLI
    clip = (qpos=zeros(36),qvel=zeros(35),boxes=[[0.0]])
    baseline = b.balance_start(clip,1,1)
    @test baseline.qpos == clip.qpos && baseline.qvel == clip.qvel
    @test isempty(baseline.boxes) && !isempty(clip.boxes)
    noisy = b.balance_start(clip,1,2)
    @test noisy == b.balance_start(clip,1,2)
    @test noisy != b.balance_start(clip,2,2)
    @test noisy != b.balance_start(clip,1,3)
    @test iszero(noisy.qpos[1:7]) && iszero(noisy.qvel[3])
    @test 0 < maximum(abs,noisy.qpos[8:36]) <= 0.005
    @test 0 < maximum(abs,noisy.qvel[1:6]) <= 0.08
    @test iszero(clip.qpos) && iszero(clip.qvel)
    @test_throws ArgumentError b.balance_eval("","",0)
    @test_throws ArgumentError b.balance_eval("","",1;selection=:invalid)
    @test b.balance_stats([]) === nothing

    foot(x,gap=0.0) = (;x,gap)
    gait = b.Strides((foot(0.),foot(0.)))
    observe(l,r) = b.observe_stride!(gait,(l,r))
    # Sliding, a hop with both feet off the floor, and a tiny scuff do not count.
    observe(foot(0.1),foot(0.1))
    observe(foot(0.2,0.05),foot(0.2,0.05))
    observe(foot(0.2),foot(0.2))
    observe(foot(0.3,0.005),foot(0.2))
    observe(foot(0.3),foot(0.2))
    @test gait.placements == [0,0]
    # Left step followed by another left step. Only alternations count.
    for x in (0.4,0.5)
        observe(foot(x,0.03),foot(0.2))
        observe(foot(x),foot(0.2))
    end
    @test gait.placements == [1,0]
    observe(foot(0.5),foot(0.6,0.02))
    observe(foot(0.5),foot(0.6))
    @test gait.placements == [1,1]
    @test b.balance_pass(:stand,nothing,0.02,0.,0.,0.01,0)
    @test !b.balance_pass(:stand,nothing,0.30,0.,0.,0.01,0)
    @test b.balance_pass(:walk,nothing,2.,2.,0.1,0.05,8)
    @test !b.balance_pass(:walk,nothing,2.,2.,0.1,0.05,0)
    @test !b.balance_pass(:walk,nothing,0.,0.,0.,0.05,8)
    @test !b.balance_pass(:walk,nothing,2.,2.,0.6,0.05,8)
    @test !b.balance_pass(:walk,nothing,2.,2.,0.1,0.3,8)
    @test !b.balance_pass(:walk,301,2.,2.,0.1,0.05,8)
end

if isfile(joinpath(SVM.asset_root(),"model.mjb"))
    @testset "G1 foot capsules against the floor" begin
        s = Simulator()
        try
            course = first(load_tables().courses)
            q = Float64.(course.qpos)
            reset!(s,q,course.qvel)
            a = BalanceCLI.foot_samples(s,(1.,0.))
            q[1] += 0.2
            q[3] += 0.1
            reset!(s,q,course.qvel)
            b = BalanceCLI.foot_samples(s,(1.,0.))
            for i in 1:2
                @test b[i].x ≈ a[i].x+0.2
                @test b[i].gap ≈ a[i].gap+0.1
            end
        finally
            close(s)
        end
    end
end
