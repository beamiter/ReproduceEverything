@testset "Right-padded batches with independent source and target vocabularies" begin
    Random.seed!(781)
    config = TransformerConfig(d_model=8,n_heads=2,n_layers=1,d_ff=16,max_len=6,dropout=0.)
    model = Seq2SeqTransformer(src_vocab_size=10,tgt_vocab_size=12,src_pad_id=10,
        tgt_pad_id=9,bos_id=7,eos_id=8,config=config)
    sources = [UInt8[2,3,4],UInt8[1]]
    targets = [Int32[],Int32[11,12]]
    inputs = deepcopy((sources,targets))
    batch = seq2seq_batch(model,sources,targets)
    @test batch.source == [2 1;3 10;4 10]
    @test batch.targets == [8 11;9 12;9 8]
    @test batch.source_lengths == [3,1]
    @test batch.target_lengths == [1,3]
    @test teacher_forcing_inputs(batch.targets,model.bos_id) == [7 7;8 11;9 12]
    @test eltype(batch.source) == eltype(batch.targets) == Int
    @test isfinite(supervised_loss(model,batch.source,batch.targets))
    fixed = seq2seq_batch(model,sources,targets;source_eos_id=6,pad_to=(5,4))
    @test fixed.source == [2 1;3 6;4 10;6 10;10 10]
    @test fixed.source_lengths == [4,2]
    @test fixed.targets == [8 11;9 12;9 8;9 9]
    @test fixed.target_lengths == [1,3]
    @test (sources,targets) == inputs
    batch.source[1,1] = 100
    batch.targets[1,2] = 100
    @test (sources,targets) == inputs
    @test_throws DimensionMismatch seq2seq_batch(model,sources,targets[1:1])
    @test_throws ArgumentError seq2seq_batch(model,[],[])
    for x in (Int[],[1,10],[0],[11],[true],[1.0],fill(1,7))
        @test_throws ArgumentError seq2seq_batch(model,[x],[[1]])
    end
    for x in ([0],[9],[7],[8],[13],[true],[1.0],fill(1,6))
        @test_throws ArgumentError seq2seq_batch(model,[[2]],[x])
    end
    for source_eos_id in (0,11,10,1,true,2.5)
        @test_throws ArgumentError seq2seq_batch(model,sources,targets;source_eos_id)
    end
    for pad_to in ((1,2),(4,1),(7,4),(4,7),(3.,4),[4,4],(3,),(true,4))
        @test_throws ArgumentError seq2seq_batch(model,sources,targets;pad_to)
    end
    Random.seed!(42)
end
