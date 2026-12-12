@testset "Position gain leaves initialization and parameter count intact" begin
    @test TransformerConfig(8, 2, 1, 16, 8, 0., 0.).position_gain == 1f0
    for gain in (-1., Inf, NaN, 1e80)
        @test_throws ArgumentError TransformerConfig(position_gain=gain)
    end
    baseline = cache_fixture(80)
    Random.seed!(80)
    config = TransformerConfig(d_model=16, n_heads=4, n_layers=2, d_ff=32,
                               max_len=8, dropout=0., position_gain=2)
    scaled = Seq2SeqTransformer(src_vocab_size=15, tgt_vocab_size=13, config=config)
    @test parameter_count(baseline) == parameter_count(scaled)
    @test Flux.trainables(baseline) == Flux.trainables(scaled)
    for part in (:encoder, :decoder)
        table(m) = getproperty(m, part).embedding.position.table
        @test table(scaled) == 2 .* table(baseline)
    end
end

@testset "Batched incremental prefixes and mask isolation" begin
    # Last source is entirely padding. Target padding differs in each column.
    src = Int32[4 9 1; 6 8 1; 1 8 1; 1 5 1]
    target = [2 2 1; 4 1 1; 4 5 1; 1 9 2; 1 1 4; 8 10 8]
    for model in (cache_fixture(48), Flux.f64(cache_fixture(48)))
        cache = init_decode_cache(model, src; max_len=6)
        reference = model(src, target)
        tol = eltype(reference) === Float64 ? 1e-12 : 1e-5
        @test_throws DimensionMismatch decode_step!(cache, [2, 2, 2])
        @test_throws DimensionMismatch decode_step!(cache, zeros(Int, 1, 2))
        @test_throws ArgumentError decode_step!(cache, [2 0 2])
        @test_throws ArgumentError decode_step!(cache, zeros(Int, 0, 3))
        @test cache.position == 0
        for step in axes(target, 1)
            logits = decode_step!(cache, target[step:step, :])
            @test size(logits) == (13, 3)
            @test logits ≈ reference[:, step, :] atol=tol rtol=tol
        end
        @test_throws ArgumentError decode_step!(cache, [2 2 2])
        reset_decode_cache!(cache)
        @test decode_step!(cache, target[1:2, :]) ≈ reference[:, 2, :] atol=tol rtol=tol
        branch = copy(cache)
        @test decode_step!(cache, target[3:6, :]) ≈ reference[:, 6, :] atol=tol rtol=tol
        @test decode_step!(branch, target[3:4, :]) ≈ reference[:, 4, :] atol=tol rtol=tol
        @test decode_step!(branch, target[5:6, :]) ≈ reference[:, 6, :] atol=tol rtol=tol
        one = init_decode_cache(model, src[:, 1])
        @test size(decode_step!(one, reshape([2, 6], :, 1))) == (13, 1)
    end
end

# With uniform eligible logits, the smallest draw selects EOS and 0.5
# selects a content token. Track how many draws each independent stream uses.
mutable struct FinishAfter <: AbstractRNG
    length::Int
    draws::Int
end
function Random.rand(rng::FinishAfter, ::Type{Float32})
    rng.draws += 1
    return rng.draws >= rng.length ? 0f0 : 0.5f0
end

struct BatchProjection{P}
    projection::P
    sizes::Vector{Int}
end
function (layer::BatchProjection)(x)
    push!(layer.sizes, size(x, 2))
    return layer.projection(x)
end

@testset "EOS removes completed columns without changing order" begin
    src = [5 6 7 8 1; 1 1 6 7 1]
    model = cache_fixture(51)
    model.output_projection.weight .= 0
    model.output_projection.bias .= 0
    sizes = Int[]
    counted = Seq2SeqTransformer(model.encoder, model.decoder,
        BatchProjection(model.output_projection, sizes), 1, 1, 2, 3, 15, 13)
    for cached in (false, true)
        empty!(sizes)
        rngs = [FinishAfter(n, 0) for n in (1, 3, 2, 8, 3)]
        outputs = greedy_decode_batch(counted, src; rng=rngs, max_new_tokens=5,
                                      temperature=1., use_cache=cached)
        @test sizes == [5, 4, 3, 1, 1]
        @test length.(outputs) == [2, 4, 3, 6, 4]
        @test (last.(outputs) .== 3) == [true, true, true, false, true]
        @test getfield.(rngs, :draws) == [1, 3, 2, 5, 3]
    end
end

@testset "Batched decoding agrees with independent sources" begin
    src = Int32[4 8 5 7 4; 1 8 9 7 2; 1 6 7 7 1; 1 5 1 9 1]
    for seed in (18, 49), temp in (0., 0.8)
        model = cache_fixture(seed; dropout=0.2)
        options = (; max_new_tokens=8, temperature=temp, top_k=6, top_p=0.95,
                     min_p=0.03, repetition_penalty=1.1, frequency_penalty=0.3,
                     presence_penalty=0.15)
        reference = [greedy_decode(model, src[:, i]; options..., rng=MersenneTwister(i))
                     for i in axes(src, 2)]
        for cached in (true, false)
            for cols in ([1, 2, 3, 4, 5], [4, 2, 5, 1, 3], [3])
                generated = greedy_decode_batch(model, src[:, cols]; options...,
                    rng=MersenneTwister.(cols), use_cache=cached)
                @test generated == reference[cols]
            end
        end
    end
    model = cache_fixture(19)
    @test_throws ArgumentError greedy_decode_batch(model, src; max_new_tokens=2, rng=[MersenneTwister(1)])
    @test_throws ArgumentError greedy_decode_batch(model, src; max_new_tokens=9)
    @test_throws ArgumentError greedy_decode_batch(model, src; max_new_tokens=2, top_p=0.)
    @test_throws ArgumentError greedy_decode(model, src; max_new_tokens=2)
end
