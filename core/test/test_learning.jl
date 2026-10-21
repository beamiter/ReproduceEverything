@testset "Sinusoidal time embedding" begin
    t = reshape(Float32[0, 0.5, 1], 1, :)
    encoded = sinusoidal_time_embedding(t)
    @test size(encoded) == (32, 3)
    @test eltype(encoded) == Float32
    @test all(isfinite, encoded)
    @test encoded[1:16, 1] == zeros(Float32, 16)
    @test encoded[17:32, 1] == ones(Float32, 16)

    # Numerical compatibility with the original default frequency formula.
    for dim in (4, 16, 32, 64)
        half = dim ÷ 2
        frequencies = exp.(Float32.(0:(half-1)) .* (-log(10000f0) / (half-1)))
        args = frequencies .* t
        @test sinusoidal_time_embedding(t, dim) ≈ vcat(sin.(args), cos.(args))
    end
    @test sinusoidal_time_embedding(t, 2) ≈ vcat(sin.(t), cos.(t))
    @test size(sinusoidal_time_embedding(zeros(Float32, 1, 0), 4)) == (4, 0)
    @test eltype(sinusoidal_time_embedding(Float64.(t), 8)) == Float64
    @test_throws ArgumentError sinusoidal_time_embedding(t, 0)
    @test_throws ArgumentError sinusoidal_time_embedding(t, 1)
    @test_throws ArgumentError sinusoidal_time_embedding(t, 3)
    @test_throws ArgumentError sinusoidal_time_embedding(t, -2)
    @test_throws DimensionMismatch sinusoidal_time_embedding(zeros(Float32, 2, 3))
end

@testset "Notebook CPU paths without CUDA" begin
    # Evaluate only pure definitions from the real notebooks. Loading the whole
    # files would launch training and try to read a user's trajectory dataset.
    for notebook in ("rectified_flow_cpu.jl", "rectified_flow_gpu.jl")
        source = read(joinpath(@__DIR__, "..", "..", "diffusion", notebook), String)
        sandbox = Module(gensym(:NotebookCPU))
        Core.eval(sandbox, :(const sinusoidal_time_embedding = $sinusoidal_time_embedding))
        definition = match(r"function get_time_embedding\(.*?\n    end"s, source).match
        Core.eval(sandbox, Meta.parse(definition))
        times = zeros(Float32, 1, 2)
        @test Core.eval(sandbox, :(get_time_embedding($times, 2))) == vcat(times, ones(Float32, 1, 2))
        @test !isdefined(sandbox, :CUDA)

        # Stub only the mean reduction, not the loss implementation. The loss
        # must stay callable when the notebook's optional CUDA import failed.
        Core.eval(sandbox, :(has_cuda() = false))
        Core.eval(sandbox, :(mean(x) = sum(x) / length(x)))
        loss_definition = match(r"function rectified_flow_loss\(.*?\nend"s, source).match
        Core.eval(sandbox, Meta.parse(loss_definition))
        x = ones(Float32, 6, 2)
        cond = zeros(Float32, 1, 2)
        if notebook == "rectified_flow_gpu.jl"
            smooth_definition = match(r"function smoothness_loss\(.*?\nend"s, source).match
            Core.eval(sandbox, Meta.parse(smooth_definition))
            @test Core.eval(sandbox, :(rectified_flow_loss((xt,t,x0,xf)->zero(xt), $x, $cond, $cond; sigma=0f0, D=2, T=3))) == 1f0
            zigzag = reshape(Float32[0, 0, 1, 0, 0, 0], 6, 1)
            condition = zeros(Float32, 1, 1)
            @test Core.eval(sandbox, :(rectified_flow_loss((xt,t,x0,xf)->$zigzag, $zigzag, $condition, $condition; sigma=0f0, D=2, T=3, λ_smooth=1f0))) > 0f0
        else
            @test Core.eval(sandbox, :(rectified_flow_loss((xt,t,x0,xf)->zero(xt), $x, $cond, $cond; sigma=0f0))) == 1f0
        end
    end
end

@testset "Qwen padding length wrapper" begin
    source = read(joinpath(@__DIR__, "..", "..", "exp", "qwen3.jl"), String)
    sandbox = Module(gensym(:QwenPadding))
    Core.eval(sandbox, :(struct Qwen3Config; context_length::Int; end))
    definition = match(r"function get_padded_size\(.*?\nend"s, source).match
    Core.eval(sandbox, Meta.parse(definition))
    definition = match(r"function padded_input_and_mask_len\(x::AbstractMatrix, v, cfg::Qwen3Config.*?\nend"s, source).match
    Core.eval(sandbox, Meta.parse(definition))
    # The actual allocation backend is Reactant; capture the pure size decision
    # before that boundary without importing Reactant or downloading weights.
    Core.eval(sandbox, :(padded_input_and_mask_len(x, v, n::Int, pad) = n))
    cfg = Core.eval(sandbox, :(Qwen3Config(4096)))
    x = ones(Int, 512, 1)
    @test Core.eval(sandbox, :(padded_input_and_mask_len($x, nothing, $cfg, 0))) == 512
    @test Core.eval(sandbox, :(padded_input_and_mask_len($x, ones(Int,1,1), $cfg, 0))) == 1024
    @test Core.eval(sandbox, :(padded_input_and_mask_len(ones(Int,128,1), nothing, Qwen3Config(256), 0))) == 256
end
