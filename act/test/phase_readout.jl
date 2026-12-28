module PhaseReadoutTests
using Test
include(joinpath(@__DIR__,"..","scripts","phase_readout.jl"))
const R = ReadoutExperiment

@testset "Separate phases without leaking the next observation" begin
    cfg = (;demos=10,validation=3)
    @test isnothing(R.check_split(cfg,R.SEEDS))
    for s in ([6000],[6009],[7000],[7002],[8000,8000],Int[],[-1],[2^32],[1.25],[true])
        @test_throws ArgumentError R.check_split(cfg,s)
    end
    @test_throws ArgumentError R.check_split((;demos=1001,validation=2),[9000])
    # Reuse the same four inputs for all phases. Each phase, actuator and
    # query has a different target, so an off-by-one index changes the result.
    h = zeros(Float32,512,1200)
    a = zeros(Float32,14,1200)
    for demo in 1:4, phase in 1:3, t in 1:100
        i = 300*(demo-1)+100*(phase-1)+t
        h[1,i] = demo
        h[2,i] = t
        a[:,i] .= (1:14) ./ 10 .+ phase*demo .+ t/100
    end
    train = (;h,a)
    @test R.pooled(h)[1,:] == repeat(Float32.(1:4),inner=3)
    @test all(==(50.5),R.pooled(h)[2,:])
    heads = R.fit_phase(train,1e-6)
    @test length(heads) == 3
    for j in 1:3
        cols = 300+100j-99:300+100j
        @test R.phase_plan(heads,h[:,cols],j) ≈ a[:,cols] atol=1e-4
    end
    @test R.errors(:phase,heads,nothing,train).mae < 1e-5
    baseline = R.fit_method(:mean,nothing,train,nothing)
    @test R.decode(:mean,baseline,nothing,nothing,2) ≈ (a[:,101:200]+a[:,1001:1100])/2
    @test_throws DimensionMismatch R.fit_phase((;h,a=a[:,1:end-1]),1e-4)
    @test_throws DimensionMismatch R.pooled(h[:,1:99])
    @test_throws ArgumentError R.phase_plan(heads,h[:,1:100],4)
    @test_throws DimensionMismatch R.phase_plan(heads,h,1)
    @test_throws ArgumentError R.fit_method(:unknown,nothing,train,1e-5)
    @test_throws ArgumentError R.fit_phase(train,0)
    h[1,1] = Inf32
    @test_throws ArgumentError R.fit_phase(train,1.0)
end
include(joinpath(@__DIR__,"..","scripts","readout_report.jl"))
@testset "Paired tracking diagnostics" begin
    mat = zeros(Float32,38,301)
    mat[17:23,1] = q = Float32.(R.cube_pose(9000))
    mat[24:37,2:end] = R.expert_actions(R.cube_pose(9000)[1:2]...)
    mat[24:37,102:201] .+= 0.125f0
    row = (;seed=9000,steps=300,first_success=0,left_hold=false,hold_steps=0,
           max_height=0.,phase_mae=[0.,0.125,0.])
    check = ReadoutReport.checked_episode
    output = check(mat,row)
    @test output.height[1] == q[3]
    @test output.action_mae[100:101] ≈ Float32[0,0.125]
    @test output.action_mae[200:201] ≈ Float32[0.125,0]
    @test_throws ErrorException check(mat,(;row...,hold_steps=2))
    @test_throws ErrorException check(mat,(;row...,seed=9001))
    @test_throws ErrorException check(mat,(;row...,phase_mae=[0.,0.,0.125]))
    @test_throws ErrorException check(mat,(;row...,max_height=0.2))
end
end
