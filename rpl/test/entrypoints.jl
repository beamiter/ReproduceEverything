# Separate, slower integration test. Provide a new optional output directory
# to keep the generated Julia checkpoints, ONNX export and metrics.
using Test, RPL, JSON3, LinearAlgebra
include("../scripts/train.jl")
include("../scripts/infer.jl")
include("../scripts/teleop.jl")
include("../scripts/sim2sim.jl")

function exercise(root,out)
    @testset "RPL training, inference and resume" begin
        for model in ["holosoma","original",string.(RPL.TERRAINS)...]
            prediction = RPLInfer.inference(root,model)
            @test length(prediction.action)==29 && all(isfinite,prediction.targets)
        end
        events = JSON3.read(read(joinpath(@__DIR__,"..","examples","gamepad.json"),String))
        episode = RPLTeleop.replay(root,events)
        @test episode.completed==150 && episode.segments[end].mode===:stopped
        @test episode.segments[end].left_target ≈ [0.35,0.13,0.13]
        @test episode.segments[end].pelvis[1] > 0.1
        for task in ("stones","slopes","stairs","distill")
            dir = joinpath(out,task)
            short = task in ("stones","slopes")
            opts = short ? ["--iterations=1","--steps=5","--minibatches=1"] :
                           ["--iterations=2","--steps=8","--minibatches=2","--seed=42","--save-every=1"]
            c = RPLTrain.arguments([task,root,dir,"--init=official","--epochs=1",opts...])
            if task=="distill"
                @test [count(==(k),RPLTrain.tiles(merge(c,(copies=5,)))) for k in RPL.TERRAINS] == [7,3,5,5]
            end
            RPLTrain.train(c)
            snapshot = joinpath(dir,"trainer.jls")
            @test RPLTrain.restore(snapshot,task).iteration == c.iterations
            @test length(readlines(joinpath(dir,"history.jsonl"))) == c.iterations
            short && continue
            @test RPLTrain.restore(joinpath(dir,"trainer-1.jls"),task).iteration == 1
            resume = joinpath(out,"resume-"*task)
            next = RPLTrain.arguments([task,root,resume,"--iterations=1","--steps=6",
                                       "--minibatches=2","--epochs=1","--resume=$snapshot"])
            RPLTrain.train(next)
            recovered = RPLTrain.restore(joinpath(resume,"trainer.jls"),task)
            @test recovered.iteration==3
            if task=="distill"
                @test recovered.trainer.iteration==3
                file = joinpath(resume,"student.onnx")
                @test RPL.load_export(file;root).params==recovered.trainer.student.params
                @test all(isfinite,RPLInfer.inference(root,file).action)
                @test sim2sim(root;steps=100,model=file).completed==100
                @test length(RPLTrain.teachers(merge(c,(teachers=out,)))) == 4
            end
        end
    end
end

BLAS.set_num_threads(1)
if isempty(ARGS)
    mktempdir(out -> exercise(ENV["RPL_ROOT"],out))
else
    length(ARGS) == 1 || error("usage: entrypoints.jl [NEW_OUT]")
    exercise(ENV["RPL_ROOT"],mkdir(only(ARGS)))
end
