# Source identity travels exclusively through encoder memory. Prefix and source
# jointly select a hand-written distribution. No reference decoder is used.
struct MultiHandDecoder
    embedding::NamedTuple
    table::Dict{Tuple{Int,Tuple},Vector{Float64}}
    trace::Vector{Tuple{Int,Tuple}}
end
function (decoder::MultiHandDecoder)(tokens,memory;self_mask=nothing,memory_mask=nothing)
    @assert size(tokens,2)==size(memory,3)
    logits=fill(-Inf,6,size(tokens,1),size(tokens,2))
    for column in axes(tokens,2)
        source=Int(memory[1,1,column])
        prefix=Tuple(Int.(tokens[2:end,column]))
        @assert !(3 in prefix) "finished hypotheses must not return to the decoder"
        key=(source,prefix)
        push!(decoder.trace,key)
        probabilities=decoder.table[key]
        @assert sum(probabilities)≈1
        logits[:,end,column] .= log.(probabilities)
    end
    logits
end
function hand_model()
    # PAD=1, BOS=2, EOS=3, A=4, B=5, C=6.
    dist(;eos=0.,a=0.,b=0.,c=0.)=Float64[0,0,eos,a,b,c]
    table=Dict{Tuple{Int,Tuple},Vector{Float64}}(
      # Source 4. A=.7 and EOS=.25 survive first. AB=.35, AC=.315
      # then evict EOS. Every third-step child is <=.175, so saved EOS wins
      # for alpha=0. At alpha=2, the longer .175 branches win instead.
      (4,())=>dist(a=.7,eos=.25,b=.05),
      (4,(4,))=>dist(b=.5,c=.45,eos=.05),
      (4,(4,5))=>dist(b=.5,c=.5),
      (4,(4,6))=>dist(b=.5,c=.5),
      # Source 5 finishes immediately and must disappear from packed rows.
      (5,())=>dist(eos=1.),
      # Source 6. The second parent B overtakes A at step two. Keep B/EOS
      # with mass .45*.9=.405, plus A/C with mass .55*.5=.275.
      (6,())=>dist(a=.55,b=.45),
      (6,(4,))=>dist(c=.5,b=.4,eos=.1),
      (6,(5,))=>dist(eos=.9,c=.1),
      (6,(4,6))=>dist(c=.9,eos=.1),
      # Source 7 keeps one live path while the other sources fork or finish.
      (7,())=>dist(c=.8,eos=.2),
      (7,(6,))=>dist(a=1.),
      (7,(6,4))=>dist(eos=1.),
    )
    trace=Tuple{Int,Tuple}[]
    decoder=MultiHandDecoder((position=(table=zeros(Float32,1,3),),),table,trace)
    encoder=function(src;mask=nothing)
        memory=zeros(Float64,1,size(src,1),size(src,2))
        for column in axes(src,2)
            memory[:,:,column] .= src[1,column]
        end
        memory
    end
    return Seq2SeqTransformer(encoder,decoder,identity,1,1,2,3,8,6),trace
end

function hand_expected(source,steps,alpha)
    penalty(n)=((5+n)/6)^alpha
    if source==4
        if steps==2
            return [[2,4,5]],log(.35)/penalty(2)
        elseif alpha==0
            return [[2,3]],log(.25)
        else
            # Equal branches are both mathematically optimal. Avoid assuming
            # an undocumented choice between exact ties.
            return [[2,4,5,5],[2,4,5,6]],log(.175)/penalty(3)
        end
    elseif source==5
        return [[2,3]],0.
    elseif source==6
        return [[2,5,3]],log(.405)/penalty(2)
    else
        return steps==2 ? ([[2,6,4]],log(.8)/penalty(2)) :
                          ([[2,6,4,3]],log(.8)/penalty(3))
    end
end

@testset "hand-computed multisource branching and finished retention" begin
    model,trace=hand_model()
    source=Int32[4 5 6 7;1 1 1 1]
    for order in ([1,2,3,4],[4,2,1,3],[3,1,4,2],[2,1,3,4]),steps in (2,3),alpha in (0.,2.)
        empty!(trace)
        result=beam_search_decode_batch(model,source[:,order];beam_size=2,
                                         max_new_tokens=steps,length_penalty=alpha,use_cache=false)
        @test length(result)==4
        for (column,index) in enumerate(order)
            accepted,score=hand_expected(Int(source[1,index]),steps,alpha)
            @test result[column][1] in accepted
            @test result[column][2]≈score atol=3e-6 rtol=3e-6
        end
        @test count(key->key[1]==5,trace)==1
        # The retained EOS for source 6 dominates its surviving .275
        # branch under both penalties. That branch need not be scored again.
        @test !((6, (4,6)) in trace)
        @test length(trace)==(steps==2 ? 8 : 11)
        @test length(Set(trace))==length(trace)
        @test all(haskey(model.decoder.table,key) for key in trace)
    end
end

@testset "Live beam slots follow their parents" begin
    model = cache_fixture(11; dropout=0.2)
    src = Int32[4 6 5 1; 5 7 7 1; 1 9 7 1; 1 1 5 1]
    cache = init_decode_cache(model, src)
    first_two = [2 2 2 2; 1 5 6 7]
    decode_step!(cache, first_two)
    # Duplicate parents, swap positions, drop sources, then reuse the spare.
    spare = nothing
    for (parents, next) in (([1, 1, 2, 3, 3, 4], [4 5 6 7 8 9]),
                            ([2, 1, 3, 5, 4, 6], [5 8 6 1 7 1]),
                            ([1, 1, 6], [7 8 9]), ([3], reshape([6], 1, 1)))
        same = src == src[:, parents]
        cache, spare = JuliaFunTransformers._gather_beams(cache, spare, parents, same)
        src = src[:, parents]
        first_two = vcat(first_two[:, parents], next)
        logits = decode_step!(cache, next)
        @test logits ≈ model(src, first_two)[:, end, :] atol=1e-5 rtol=1e-5
    end
end

@testset "Packed beam search matches individual sources" begin
    src = Int32[4 7 1 7 8; 5 7 1 7 5; 1 6 1 6 7; 1 1 1 1 1]
    for seed in (18, 51), width in (1, 3, 12), alpha in (0., 1.5)
        model = cache_fixture(seed; dropout=0.2)
        options = (; max_new_tokens=8, beam_size=width, length_penalty=alpha)
        expected = [beam_search_decode(model, column; options..., use_cache=false) for column in eachcol(src)]
        for cached in (true, false)
            actual = beam_search_decode_batch(model, src; options..., use_cache=cached)
            @test first.(actual) == first.(expected)
            @test all(isapprox.(last.(actual), last.(expected); atol=2e-5, rtol=2e-5))
            @test first(actual[2]) == first(actual[4])
            @test last(actual[2]) ≈ last(actual[4]) atol=2e-5 rtol=2e-5
        end
    end
    model = cache_fixture(42)
    @test_throws ArgumentError beam_search_decode_batch(model, src; beam_size=0, max_new_tokens=4)
    @test_throws ArgumentError beam_search_decode_batch(model, src; max_new_tokens=9)
    @test_throws ArgumentError beam_search_decode_batch(model, src; length_penalty=Inf, max_new_tokens=4)
    @test_throws ArgumentError beam_search_decode(model, src; max_new_tokens=4)
    @test_throws DimensionMismatch beam_search_decode_batch(model, zeros(Int, 3, 0); max_new_tokens=4)
end

@testset "Beam scoring preserves finite sums and narrow support" begin
    model = cache_fixture(19)
    model.output_projection.weight .= 0
    model.output_projection.bias .= -3f38
    model.output_projection.bias[1:2] .= 0
    model.output_projection.bias[3] = -Inf
    src = [4 7; 6 5]
    for cached in (true, false)
        beams = beam_search_decode_batch(model, src; beam_size=3, max_new_tokens=3,
                                          length_penalty=0, use_cache=cached)
        @test all(b -> isfinite(last(b)) && last(b) ≈ 3Float64(-3f38), beams)
        @test last(beam_search_decode(model, src[:,1]; beam_size=3, max_new_tokens=3,
                                     length_penalty=0, use_cache=cached)) ≈ 3Float64(-3f38)
    end
    model.output_projection.bias[1:2] .= 3f38
    results = beam_search_decode_batch(model, src; max_new_tokens=3, length_penalty=0)
    @test all(r -> last(r) ≈ 6Float64(-3f38), results)
    @test last(beam_search_decode(model, src[:,1]; max_new_tokens=3,
                                  length_penalty=0)) ≈ 6Float64(-3f38)
    model.output_projection.bias[1:2] .= 0
    model.output_projection.bias[3:end] .= -Inf
    @test_throws ArgumentError beam_search_decode_batch(model, src; max_new_tokens=3)
    model.output_projection.bias[3] = 0
    @test all(result -> first(result) == [2,3], beam_search_decode_batch(model, src; max_new_tokens=3))
end

@testset "One decoder projection per step for all live beams" begin
    model = cache_fixture(107)
    model.output_projection.bias[model.eos_id] = -100
    source_widths, target_widths, sizes = Int[], Int[], Int[]
    layers = map(model.decoder.layers) do layer
        JuliaFunTransformers.DecoderLayer(record_attention(layer.self_attention, target_widths),
            record_attention(layer.cross_attention, source_widths), layer.feed_forward,
            layer.self_attention_norm, layer.cross_attention_norm, layer.feed_forward_norm,
            layer.residual_dropout)
    end
    decoder = TransformerDecoder(model.decoder.embedding, layers, model.decoder.final_norm)
    counted = Seq2SeqTransformer(model.encoder, decoder, BatchProjection(model.output_projection, sizes),
                                 1, 1, 2, 3, 15, 13)
    src = [4 7 5; 5 7 7; 1 6 1; 1 1 1]
    outputs = beam_search_decode_batch(counted, src; beam_size=3, max_new_tokens=6)
    @test all(r -> length(first(r)) == 7, outputs)
    @test sizes == [3, 9, 9, 9, 9, 9]
    @test source_widths == fill(4, 2*length(layers))
    @test target_widths == fill(1, 6*2*length(layers))
    # Immediate EOS dominates all other continuations, even after length
    # normalization. Neither the beam width nor the nominal horizon adds work.
    model.output_projection.weight .= 0
    model.output_projection.bias .= 0
    model.output_projection.bias[3] = 15
    empty!(sizes)
    results = beam_search_decode_batch(counted, src; beam_size=3, max_new_tokens=8)
    @test sizes == [3]
    @test all(r -> first(r) == [2,3], results)
end

@testset "Bounded beam token selection keeps exact stable ties" begin
    rng = MersenneTwister(417)
    for T in (Float32, Float64), n in (19, 128, 16000), width in (1, 4, 16, 17)
        # Many identical scores, including ties across the cutoff.
        values = T.(rand(rng, -3:0, n))
        values[1:3:end] .= -Inf
        expected = filter(i -> isfinite(values[i]), sortperm(values; rev=true))[1:min(width, count(isfinite, values))]
        @test JuliaFunTransformers._beam_tokens(values, width) == expected
        @test isempty(JuliaFunTransformers._beam_tokens(fill(T(-Inf), n), width))
    end
end
