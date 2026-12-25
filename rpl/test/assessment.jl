include("../scripts/assess.jl")
include("../scripts/eval_teacher.jl")
@testset "Matched terrain assessment" begin
    row = (;kind=:stairs_up,seed=3,terrain_sha256="tile",clip_sha256="clip",clip_start=2.5,
           vx=0.5,yaw_rate=0.2,stand=1,reason=:gravity,step=40)
    finished = merge(row,(;reason=:motion_end,step=376))
    report(rows) = (;difficulty=0.2,rows,total=RPLAssess.summarize(rows))
    before = report([row,merge(row,(;seed=4))])
    after = report([finished,merge(row,(;seed=4))])
    result = RPLAssess.compare(before,after)
    @test result.matched == 2
    @test result.before.early_falls == 2 && result.after.early_falls == 1
    @test result.prevented == 1 && result.regressed == 0
    @test RPLAssess.compare(after,before).regressed == 1
    @test_throws ArgumentError RPLAssess.compare(before,report([row]))
    @test_throws ArgumentError RPLAssess.compare(before,merge(after,(;difficulty=0.3)))
    @test_throws ArgumentError RPLAssess.compare(before,report([row,merge(row,(;seed=4,vx=0.7))]))
    @test_throws ArgumentError RPLAssess.compare(before,report([row,merge(row,(;seed=4,clip_sha256="other"))]))
    @test_throws ArgumentError RPLEvalTeacher.evaluate("";difficulty=2)
    @test RPLEvalTeacher.summarize([2,5],[:motion_end,:gravity],10).timeout_fraction == 0.5
    @test isnothing(RPLEvalTeacher.summarize(Int[],Symbol[],9).mean_episode_length)
end

@testset "Initial state pairing and unavailable contact telemetry" begin
    row = (;kind=:stepping_stones_columns,seed=1,terrain_sha256="a",clip_sha256="b",
           clip_start=1.25,vx=0.5,yaw_rate=0,stand=1,step=70,reason=:gravity)
    report(r) = (;difficulty=0.2,rows=[r],total=RPLAssess.summarize([r]))
    a = report(merge(row,(;state_sha256="x")))
    b = report(merge(row,(;state_sha256="y")))
    @test_throws ArgumentError RPLAssess.compare(a,b)
    @test RPLAssess.compare(a,a).state_verified
    expanded = report(merge(only(a.rows),(;terrain_sha256="extended",center_sha256="a")))
    @test_throws ArgumentError RPLAssess.compare(a,expanded)
    @test RPLAssess.compare(a,expanded;center_only=true).changed_maps == 1
    @test_throws ArgumentError RPLAssess.compare(b,expanded;center_only=true)
    wrong = report(merge(only(expanded.rows),(;center_sha256="other")))
    @test_throws ArgumentError RPLAssess.compare(a,wrong;center_only=true)
    @test !RPLAssess.compare(report(row),a).state_verified
    mixed = merge(a,(;rows=[row,only(a.rows)]))
    @test_throws ArgumentError RPLAssess.compare(mixed,mixed)
    @test_throws ArgumentError RPLAssess.assess("";terrain=:unknown)
    trace = RPLAssess.StoneTrace(0.5f0,0.7f0,3,1,true,false)
    d = RPLAssess.diagnostics(trace)
    @test d.last_x == 0.7f0
    @test isnothing(d.supported_outside) && isnothing(d.platform_samples) && isnothing(d.downward_samples)
end

if haskey(ENV,"RPL_ROOT") && haskey(ENV,"MUJOCO_LIBRARY")
    @testset "Released G1 stone teacher on four previous falls" begin
        report = RPLAssess.assess(ENV["RPL_ROOT"];terrain=:stepping_stones_columns,
                                  trials=4,seed=33,difficulty=0.2)
        @test [r.seed for r in report.rows] == [33,37,41,45]
        @test only(report.by_terrain).kind === :stepping_stones_columns
        @test report.total.falls == 0
        @test all(r -> r.reason === :motion_end,report.rows)
        for r in report.rows
            if iszero(r.vx)
                @test abs(r.last_x-r.start_x) < 0.3
            else
                @test sign(r.vx)*(r.last_x-r.start_x) > 1.5
                isnothing(r.supported_outside) || @test r.supported_outside
            end
            isnothing(r.downward_samples) || @test r.downward_samples == 0
        end
    end
end
