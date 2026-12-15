module WatchYourStepCheckpointTests

using Test
using JSON3
using MotionControl.WatchYourStep

# Keep the test independent of Python, external weights and GPU libraries.
function write_checkpoint(path, tensors; bf16=(), offset_delta=0)
    data = IOBuffer()
    header = Dict{String,Any}("__metadata__" => (; architecture="test"))
    for (name, values) in tensors
        start = position(data)
        flat = values isa Matrix ? vec(permutedims(values)) : vec(values)
        bits = reinterpret(UInt32, flat)
        if name in bf16
            write(data, htol.(UInt16.(bits .>> 16)))
        else
            write(data, htol.(bits))
        end
        header[name] = (; dtype=name in bf16 ? "BF16" : "F32", shape=size(values),
                         data_offsets=(start + offset_delta, position(data) + offset_delta))
    end
    json = JSON3.write(header)
    json *= repeat(" ", mod(-sizeof(json), 8))
    open(path, "w") do io
        write(io, htol(UInt64(sizeof(json))), json, take!(data))
    end
    return path
end

@testset "Watch Your Step safetensors checkpoints" begin
    predictor = Dict(
        "predictor.dense.0.weight" => Float32[1 2 3; -1 4 2],
        "predictor.dense.0.bias" => Float32[1, -2],
        "predictor.input_mean" => Float32[1, 2, 3],
        "predictor.input_std" => Float32[2, 4, 1],
    )
    actor = Dict("actor.dense.0.weight" => Float32[1 3; 2 -1],
                 "actor.dense.0.bias" => Float32[2, 1])
    state = Float32[3, 10, 2]
    mktempdir() do dir
        single = mkpath(joinpath(dir, "single"))
        path = write_checkpoint(joinpath(single, "model.safetensors"), merge(predictor, actor);
                                bf16=("predictor.dense.0.weight", "actor.dense.0.bias"))
        model = load_watch_your_step(path)
        @test model.predictor.weights[1] == predictor["predictor.dense.0.weight"]
        @test predict_footholds(model.predictor, state) == Float32[3, 3]
        @test policy_action(model.actor, Float32[3, 3]) == Float32[14, 4]
        @test load_watch_your_step(single).actor.biases == model.actor.biases
        @test load_foothold_predictor(path).input_std == predictor["predictor.input_std"]

        write_checkpoint(joinpath(dir, "p.safetensors"), predictor)
        write_checkpoint(joinpath(dir, "a.safetensors"), actor)
        index = joinpath(dir, "model.safetensors.index.json")
        mapping = merge(Dict(k => "p.safetensors" for k in keys(predictor)),
                        Dict(k => "a.safetensors" for k in keys(actor)))
        write(index, JSON3.write((; weight_map=mapping)))
        @test load_watch_your_step(dir).actor.weights == model.actor.weights
        @test load_foothold_predictor(index).weights == model.predictor.weights
        @test_throws ArgumentError load_watch_your_step(joinpath(dir, "p.safetensors"))

        mapping["actor.dense.0.weight"] = "p.safetensors"
        write(index, JSON3.write((; weight_map=mapping)))
        @test_throws ArgumentError load_watch_your_step(dir)
        mapping["actor.dense.0.weight"] = "../outside.safetensors"
        write(index, JSON3.write((; weight_map=mapping)))
        @test_throws ArgumentError load_watch_your_step(index)
        write_checkpoint(path, predictor; offset_delta=1)
        @test_throws ArgumentError load_foothold_predictor(path)
        write_checkpoint(path, predictor)
        open(io -> truncate(io, filesize(path) - 1), path, "a")
        @test_throws ArgumentError load_foothold_predictor(path)
        write(path, htol(typemax(UInt64)))
        @test_throws ArgumentError load_foothold_predictor(path)
    end
end

end
