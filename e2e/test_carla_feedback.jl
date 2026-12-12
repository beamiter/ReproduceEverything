module FeedbackScheduleTests
using Test,Random
include("load_runtime.jl");using .JuliaFunE2E
@testset "fixed feedback drivers never hide teacher or recorded controls" begin
    @test feedback_driver(:teacher_pulse,30)===:recorded
    @test feedback_driver(:teacher_pulse,31)===:teacher
    @test feedback_driver(:teacher_pulse,50)===:teacher
    @test feedback_driver(:teacher_pulse,51)===:policy
    @test feedback_driver(:action_replay,99)===:recorded
    @test feedback_driver(:teacher_shadow,99)===:teacher
    @test all(feedback_driver(mode,31)===:policy for mode in (:normal,:black,:frozen,:shuffle))
    @test feedback_driver(:fixed,31)===:fixed
    @test_throws ErrorException feedback_driver(:other,1)
    @test_throws ErrorException feedback_driver(:normal,0)
    @test fieldnames(RouteObservation)==(:image,:speed,:command)
end
end
module FeedbackCLITests
using Test
include("run_carla_feedback.jl");include("replay_carla_feedback.jl")
@testset "feedback replay validates options and native pixel layout" begin
    @test feedback_main(["--help"])===nothing
    @test_throws ErrorException feedback_main(["--unknown","x"])
    @test replay_feedback_main(["--help"])===nothing
    @test_throws ErrorException replay_feedback_main(["--unknown","x"])
    mktempdir() do dir
        # A format fixture, never a driving sample/result.
        image=reshape(Float32.(UInt8.(mod.(0:64*40*3-1,256))),64,40,3)./255f0
        JuliaFunE2E.write_rgb_ppm(joinpath(dir,"pixels.ppm"),image)
        @test _feedback_rgb(joinpath(dir,"pixels.ppm");ppm=true)==image
        write(joinpath(dir,"bad.ppm"),"P6\n40 64\n255\n")
        @test_throws ErrorException _feedback_rgb(joinpath(dir,"bad.ppm");ppm=true)
    end
end
end
