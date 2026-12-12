@testset "Signed relative score offsets and repeated-bucket gradients" begin
    JT = JuliaFunTransformers
    @test_throws ArgumentError TransformerConfig(relative_bias_radius=-1)
    @test_throws ArgumentError MultiHeadAttentionBlock(8,2;relative_bias_radius=-1)
    @test TransformerConfig(8,2,1,16,12,0.,0.,1.,false).relative_bias_radius==0
    scores = zeros(Float64,8,4,2,3)
    bias = [0.2 -0.1; 0.8 0.3; -0.7 0.9; 0.4 0.2; 1. 0.3; 1.4 -0.9; -0.7 0.3]
    for offset in (0,1,4,12)
        x = JT._relative_scores(scores,bias,offset)
        expected = similar(scores)
        tally = zeros(size(bias))
        for b in 1:3,h in 1:2,q in 1:4,k in 1:8
            row = clamp(k-q-offset,-3,3)+4
            expected[k,q,h,b] = bias[row,h]
            tally[row,h] += 1
        end
        @test x == expected
        @test all(iszero,scores)
        g = Flux.gradient(z -> sum(JT._relative_scores(scores,z,offset)),bias)[1]
        @test g == tally
    end
    @test JT._relative_scores(scores,nothing,0) === scores
    @test_throws DimensionMismatch JT._relative_scores(scores,zeros(4,2),0)
    @test_throws DimensionMismatch JT._relative_scores(scores,zeros(5,3),0)
    @test_throws ArgumentError JT._relative_scores(scores,bias,-1)
    @test_throws ArgumentError JT._relative_scores(scores,bias,typemax(Int))
    # Give every key a distinct value, so a reversed sign is visible even
    # when the dot products are zero. The second query sees no valid keys.
    attention = MultiHeadAttentionBlock(identity,identity,identity,identity,identity,2,2,nothing,bias)
    q = zeros(4,2,1)
    k = zeros(4,5,1)
    v = reshape(collect(1.:20.),4,5,1)
    mask = falses(5,2)
    mask[:,2] .= true
    mask[3,1] = true
    actual = attention(q,k,v;mask)
    @test all(iszero,actual[:,2,1])
    for h in 1:2
        probabilities = exp.([bias[min(i-1,3)+4,h] for i in 1:5])
        probabilities[3] = 0.
        probabilities ./= sum(probabilities)
        rows = (2h-1):2h
        @test actual[rows,1,1] ≈ v[rows,:,1]*probabilities
    end
end

function relative_model(radius,rotary)
    Random.seed!(881)
    config = TransformerConfig(d_model=16,n_heads=2,n_layers=1,d_ff=32,max_len=10,
                               position_gain=0,rotary=rotary,dropout=0.,relative_bias_radius=radius)
    model = Seq2SeqTransformer(src_vocab_size=12,tgt_vocab_size=12,config=config)
    Flux.testmode!(model)
    return model
end

@testset "Relative bias is independent, trainable and cache-aware" begin
    src = [4 7 6; 5 1 8; 1 1 7; 1 1 4]
    target = [2 2 2;4 7 1;5 3 8;3 1 7;1 1 4;1 1 3]
    for rotary in (false,true)
        plain = relative_model(0,rotary)
        model = relative_model(3,rotary)
        @test parameter_count(model)-parameter_count(plain)==3*2*7
        @test model(src,target)==plain(src,target)
        tables = (model.encoder.layers[1].self_attention.relative_bias,
                  model.decoder.layers[1].self_attention.relative_bias,
                  model.decoder.layers[1].cross_attention.relative_bias)
        @test all(t -> size(t)==(7,2) && all(iszero,t),tables)
        @test all(tables[i]!==tables[j] for i in 1:3 for j in i+1:3)
        if rotary
            state = Flux.setup(Flux.Adam(0.001),model)
            @test isfinite(train_step!(model,state,src,target[2:end,:]))
            @test all(t -> all(isfinite,t) && !iszero(t),tables)
        end
        rng = MersenneTwister(89)
        for t in tables
            t .= randn(rng,Float32,size(t))
        end
        model.output_projection.bias[3] = -100
        Flux.testmode!(model)
        expected = model(src,target)
        cache = init_decode_cache(model,src)
        for chunk in (1:1,2:4,5:6)
            @test decode_step!(cache,target[chunk,:]) ≈ expected[:,last(chunk),:] atol=1f-5
        end
        @test greedy_decode_batch(model,src;max_new_tokens=8) ==
              greedy_decode_batch(model,src;max_new_tokens=8,use_cache=false)
        cached = beam_search_decode_batch(model,src;max_new_tokens=8,beam_size=3)
        full = beam_search_decode_batch(model,src;max_new_tokens=8,beam_size=3,use_cache=false)
        for b in axes(src,2)
            @test length(cached[b][1])==9
            @test cached[b][1]==full[b][1]
            @test cached[b][2] ≈ full[b][2] atol=1e-5
        end
    end
    Random.seed!(42)
end
