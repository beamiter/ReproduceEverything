# Closed-form reference on each pair uses only the relative position.
# Keys and queries rotate, while values stay in the original basis.
function rotary_reference(q,k,v,head_dim)
    output = zeros(Float64,size(q))
    for batch in axes(q,3), first in 1:head_dim:size(q,1), t in axes(q,2)
        scores = zeros(size(k,2))
        for u in axes(k,2), pair in 0:head_dim÷2-1
            i = first+2pair
            θ = (t-u)*10000.0^(-2pair/head_dim)
            a,b = Float64.(q[i:i+1,t,batch])
            c,d = Float64.(k[i:i+1,u,batch])
            scores[u] += ((a*c+b*d)*cos(θ)+(a*d-b*c)*sin(θ))/sqrt(head_dim)
        end
        weights = exp.(scores .- maximum(scores))
        weights ./= sum(weights)
        for i in first:first+head_dim-1
            output[i,t,batch] = sum(weights .* v[i,:,batch])
        end
    end
    return output
end

@testset "Rotary attention against relative-angle scores" begin
    JT = JuliaFunTransformers
    @test_throws ArgumentError TransformerConfig(d_model=6,n_heads=2,rotary=true)
    @test !TransformerConfig(d_model=6,n_heads=2).rotary
    @test !TransformerConfig(8,2,1,16,12,0.,0.,2.).rotary
    config = TransformerConfig(d_model=16,n_heads=2,n_layers=1,d_ff=32,
                               dropout=0.,max_len=20,rotary=true,position_gain=0)
    rot = JT._rotary_table(config)
    @test_throws ArgumentError MultiHeadAttentionBlock(8,2;rotation=rot)
    attention = MultiHeadAttentionBlock(identity,identity,identity,identity,identity,2,8,rot)
    rng = MersenneTwister(175)
    q,k,v = randn(rng,Float32,16,4,3),randn(rng,Float32,16,7,3),randn(rng,Float32,16,7,3)
    @test attention(q,k,v) ≈ rotary_reference(q,k,v,8) atol=2e-6
    @test all(iszero,attention(q,k,v;mask=trues(7,4)))
    heads = JT._split_heads(q,2,8)
    saved = copy(heads)
    rotated = JT._rotary_heads(heads,rot,0)
    @test heads == saved
    @test rotated[:,1,:] == heads[:,1,:]
    @test sum(abs2,rotated;dims=1) ≈ sum(abs2,heads;dims=1) rtol=2e-6
    @test JT._rotary_heads(heads[:,3:end,:],rot,2) == rotated[:,3:end,:]
    @test_throws DimensionMismatch JT._rotary_heads(heads,rot,-1)
    @test_throws DimensionMismatch JT._rotary_heads(heads,rot,typemax(Int))
    @test_throws DimensionMismatch JT._rotary_heads(heads[1:7,:,:],rot,0)
    # A rotation is orthogonal, so the derivative of its squared norm is
    # the same for every offset. This catches bad strides in the pullback.
    grad = Flux.gradient(x -> sum(abs2,JT._rotary_heads(x,rot,7)),heads)[1]
    @test grad ≈ 2heads rtol=eps(Float32)
    @test maximum(abs,grad-2heads) <= 1f-6
end

function make_rotary(seed;rotary=true,gain=0)
    Random.seed!(seed)
    config = TransformerConfig(d_model=16,n_heads=2,n_layers=2,d_ff=32,max_len=12,
                               dropout=0.,rotary=rotary,position_gain=gain)
    model = Seq2SeqTransformer(src_vocab_size=16,tgt_vocab_size=16,config=config)
    Flux.testmode!(model)
    return model
end

@testset "Rotary attention in full, cached and branched generation" begin
    src = [4 6 9;7 5 7;1 4 1;1 9 1]
    target = [2 2 2;4 5 1;7 3 6;3 1 7;1 8 9;1 10 5]
    for gain in (0,1)
        plain = make_rotary(733;rotary=false,gain)
        model = make_rotary(733;gain)
        @test parameter_count(model)==parameter_count(plain)
        @test all(a==b for (a,b) in zip(Flux.trainables(model),Flux.trainables(plain)))
        @test model.encoder.layers[1].self_attention.rotation === model.encoder.layers[2].self_attention.rotation
        @test model.decoder.layers[1].self_attention.rotation === model.decoder.layers[2].cross_attention.rotation
        @test model(src,target) != plain(src,target)
        @test model(src,target)[:,:,1] ≈ model(src[1:2,1],target[:,1])[:,:,1] atol=2e-6
        logits = model(src,target)
        for widths in ((6,), (1,3,2), (2,2,1,1), (1,1,1,1,1,1))
            cache = init_decode_cache(model,src;max_len=6)
            cursor = 0
            for width in widths
                chunk = target[cursor+1:cursor+width,:]
                cursor += width
                @test decode_step!(cache,chunk) ≈ logits[:,cursor,:] atol=3f-6
            end
            @test cache.position==6
            reset_decode_cache!(cache)
            @test decode_step!(cache,target[1:2,:]) ≈ logits[:,2,:] atol=3f-6
            branch = copy(cache)
            @test decode_step!(branch,target[3:6,:]) ≈ logits[:,end,:] atol=3f-6
            @test cache.position==2
            changed = vcat(target[1:2,:],fill(6,3,3))
            @test decode_step!(cache,changed[3:5,:]) ≈ model(src,changed)[:,end,:] atol=3f-6
        end
        # Avoid coincidental first-step EOS in the random model.
        model.output_projection.bias[3] = -100
        greedy = greedy_decode_batch(model,src;max_new_tokens=8)
        @test all(x -> length(x)==9,greedy)
        @test greedy==greedy_decode_batch(model,src;max_new_tokens=8,use_cache=false)
        cached = beam_search_decode_batch(model,src;beam_size=3,max_new_tokens=8)
        full = beam_search_decode_batch(model,src;beam_size=3,max_new_tokens=8,use_cache=false)
        for b in axes(src,2)
            @test greedy[b]==greedy_decode(model,src[:,b];max_new_tokens=8)
            single = beam_search_decode(model,src[:,b];beam_size=3,max_new_tokens=8)
            @test length(cached[b][1])==9
            @test cached[b][1]==full[b][1]==single[1]
            @test cached[b][2] ≈ full[b][2] atol=5e-6
            @test cached[b][2] ≈ single[2] atol=5e-6
        end
    end
    Random.seed!(42)
end

@testset "The rotary table is frozen during training" begin
    model = make_rotary(51)
    table = model.decoder.layers[1].self_attention.rotation.table
    coefficients = copy(table)
    q = copy(model.decoder.layers[1].self_attention.query_projection.weight)
    optimizer = Flux.setup(Flux.Adam(0.001),model)
    loss = train_step!(model,optimizer,[4 5;6 7;1 8],[4 5;6 7;3 8;1 3])
    @test isfinite(loss)
    @test model.decoder.layers[1].self_attention.query_projection.weight != q
    @test table == coefficients
    Random.seed!(42)
end
