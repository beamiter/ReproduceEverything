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
