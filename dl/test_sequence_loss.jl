@testset "Discard target padding before loss and gradient" begin
    source = Float32[0 3; 1 -2; 3 4; 2 5]
    for ε in (0.,0.1), invalid in (NaN32, -Inf32, Inf32)
        # Column 2 and the first column of the second sequence are padding.
        x = reshape(hcat(source[:,1], fill(invalid,4,2), source[:,2]),4,2,2)
        y = [3 1; 1 4]
        saved = copy(x)
        loss(z) = sequence_crossentropy(z, y; pad_id=1, label_smoothing=ε)
        value, (gradient,) = Flux.withgradient(loss, x)
        @test isequal(saved,x)
        @test isfinite(value) && all(isfinite,gradient)
        @test all(iszero,gradient[:,2,1]) && all(iszero,gradient[:,1,2])
        expected = 0.
        for (i,tid) in enumerate((3,4))
            logits = Float64.(source[:,i])
            weights = fill(ε/4,4)
            weights[tid] += 1-ε
            probabilities = exp.(logits)./sum(exp.(logits))
            expected -= sum(weights .* log.(probabilities))/2
            @test gradient[:,i,i] ≈ (probabilities-weights)/2 atol=1e-7
        end
        @test value ≈ expected atol=2e-7
        @test sequence_perplexity(x,y;pad_id=1,label_smoothing=ε) ≈ exp(expected) rtol=2e-6
    end
end

@testset "Long and high-dynamic-range sequence reductions" begin
    for (m,n) in ((0.,65536),(40.,2048)), ε in (0.,0.1)
        logits = zeros(Float16,4,n,1)
        logits[2,:,:] .= m
        targets = fill(Int32(3),n)
        f(x) = sequence_crossentropy(x,targets;pad_id=1,label_smoothing=ε)
        value,(grad,) = Flux.withgradient(f,logits)
        expected = log(3+exp(m)) - ε*m/4
        @test value isa Float32
        @test isapprox(value,expected;rtol=4e-6)
        @test eltype(grad) === Float16 && all(isfinite,grad)
        @test grad[3,1,1] < 0 && grad[2,1,1] > 0
        probs = [1.,exp(m),1.,1.] ./ (3+exp(m))
        weights = [ε/4,ε/4,1-3ε/4,ε/4]
        @test Float64.(grad[:,1,1]) ≈ (probs-weights)/n atol=3e-7
        @test grad[:,end,1] == grad[:,1,1]
    end
    for T in (Float32, Float64)
        peak = T(0.875)*floatmax(T)
        logits = reshape(T[0,peak,-peak],3,1,1)
        ε = T(0.125)
        value,(grad,) = Flux.withgradient(logits) do x
            sequence_crossentropy(x,[2];pad_id=1,label_smoothing=ε)
        end
        @test isfinite(value) && value ≈ ε*peak
        @test vec(grad) ≈ T[-ε/3,2ε/3,-ε/3] atol=2eps(T)
        # The sum need not fit the score type when the mean does.
        many = repeat(reshape(T[0,0,peak],3,1,1),1,8,1)
        f(x) = sequence_crossentropy(x,fill(2,8);pad_id=1)
        value,(grad,) = Flux.withgradient(f,many)
        @test isfinite(value) && value ≈ peak
        @test grad[:,1,1] ≈ T[0,-1/8,1/8] atol=2eps(T)
    end
end

@testset "Vocabulary IDs and sequence metric shape checks" begin
    x = ones(Float32,4,2,1)
    for f in (sequence_crossentropy,sequence_perplexity,token_accuracy,token_f1,sequence_exact_match)
        for y in ([0,2],[3,5],[1.,3.],Bool[true,false])
            @test_throws ArgumentError f(x,y;pad_id=1)
        end
        @test_throws ArgumentError f(x,[2,3];pad_id=true)
        @test_throws ArgumentError f(x,[2,3];pad_id=0)
        @test_throws DimensionMismatch f(x[:,:,1],[2,3];pad_id=1)
        @test_throws DimensionMismatch f(x,[2];pad_id=1)
        @test_throws ArgumentError f(x,[1,1];pad_id=1)
    end
end

@testset "Compact teacher forcing agrees with the full vocabulary projection" begin
    Random.seed!(411)
    config = TransformerConfig(d_model=16,n_heads=4,n_layers=1,d_ff=32,max_len=10,dropout=0.)
    model = Seq2SeqTransformer(src_vocab_size=13,tgt_vocab_size=12,config=config)
    src = [4 5 8; 5 8 10; 1 1 7; 1 1 6]
    targets = [7 4 5; 3 7 10; 1 3 9; 1 1 3; 1 1 1]
    saved = copy(targets)
    Flux.testmode!(model)
    function dense(m)
        scores = m(src,teacher_forcing_inputs(targets,2))
        sequence_crossentropy(scores,targets;pad_id=1,label_smoothing=0.1)
    end
    compact(m) = supervised_loss(m,src,targets;label_smoothing=0.1)
    @test dense(model) ≈ compact(model) atol=1f-6
    @test size(model(src,teacher_forcing_inputs(targets,2))) == (12,5,3)
    full_gradient = Flux.gradient(dense,model)[1]
    small_gradient = Flux.gradient(compact,model)[1]
    old,new = Flux.trainables(full_gradient),Flux.trainables(small_gradient)
    @test !isempty(old) && length(old)==length(new)
    for (x,y) in zip(old,new)
        @test x ≈ y rtol=1f-5 atol=2f-6
    end
    reference = deepcopy(model)
    expected = dense(reference)
    before = copy(model.output_projection.weight)
    Flux.update!(Flux.setup(Flux.Descent(0.05),reference),reference,full_gradient)
    loss = train_step!(model,Flux.setup(Flux.Descent(0.05),model),src,targets;label_smoothing=0.1)
    @test loss ≈ expected atol=1f-6
    @test model.output_projection.weight != before
    for (x,y) in zip(Flux.trainables(model),Flux.trainables(reference))
        @test x ≈ y rtol=1f-5 atol=2f-6
    end
    @test targets == saved
    @test_throws ArgumentError supervised_loss(model,src,fill(1,5,3))
    @test_throws ArgumentError supervised_loss(model,src,fill(-1,5,3))
    @test_throws ArgumentError supervised_loss(model,src,fill(13,5,3))
    Random.seed!(42)
end

@testset "Gradient rejection and custom projection shape" begin
    encoder = (tokens;mask=nothing) -> nothing
    decoder = (tokens,memory;self_mask=nothing,memory_mask=nothing) -> ones(Float32,2,size(tokens)...)
    function projector(input)
        ndims(input)==3 || error("a custom projection must keep the original sequence and batch")
        return vcat(input,-input)
    end
    custom = Seq2SeqTransformer(encoder,decoder,projector,1,1,2,3,5,4)
    src = [4,5]
    target = [4,3,1]
    @test supervised_loss(custom,src,target) ≈
          sequence_crossentropy(custom(src,[2,4,3]),target;pad_id=1)
    # The output is finite but sqrt has infinite slope at zero. No tensor
    # or optimizer state may be updated in this situation.
    layer = Flux.Dense(zeros(Float32,4,2),zeros(Float32,4),sqrt)
    broken = Seq2SeqTransformer(encoder,decoder,layer,1,1,2,3,5,4)
    @test isfinite(supervised_loss(broken,src,target))
    state = Flux.setup(Flux.Adam(),broken)
    saved = deepcopy(state)
    before = deepcopy(Flux.trainables(broken))
    @test_throws ErrorException train_step!(broken,state,src,target)
    @test isequal(before, Flux.trainables(broken))
    @test state == saved
end
