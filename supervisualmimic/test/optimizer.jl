using Random: Xoshiro

@testset "Muon and Adam reference steps" begin
    # torch.optim.{Adam,Muon} CPU (2.16.0, same Muon code as upstream's
    # 2.15.0), casting Newton-Schulz to Float32. The first step skips the
    # output bias entirely. Its Adam bias correction must start on step two.
    steps = ((Float32[3 -0.5; 0.1 2], Float32[-2 0.05; 4 0.3; 0.5 -0.8], nothing),
             (Float32[0.12 0.25; 0 -0.0625], Float32[0.04 -0.1; 0 -0.125; 0.125 0.05], Float32[0.2]),
             (Float32[-0.01 0.06; 0.12 0.0625], Float32[0.05 0.4; -0.3 -0.125; 0.1 0.01], Float32[-0.4]))
    for actor in (false, true)
        p = SVM._actor_mlp(Xoshiro(5), 2, (2, 3), 1)
        w1, w2 = (h.affine.w for h in p.hidden)
        w1 .= Float32[0.3 -0.2; 0.25 -0.1]
        w2 .= Float32[0.5 -0.125; 0.25 -0.375; 0.125 0.0625]
        p.output.b .= -0.25f0
        opt = SVM._optimizer(p, 0.02f0; actor)
        original = copy(p.output.w)
        for ((a, b, c), expected) in zip(steps, (5.8517094, 0.40762267, 0.6784035))
            grads = (hidden=((affine=(w=a,),), (affine=(w=b,),)), output=(b=c,))
            @test SVM._optimize!(opt, p, grads) ≈ expected atol=1f-6
        end
        @test p.output.w == original
        if actor
            @test w1 ≈ Float32[0.24529545 -0.18978566; 0.20242064 -0.13192131] atol=1f-6
            @test w2 ≈ Float32[0.50072163 -0.12200145; 0.24398884 -0.36666602; 0.10651892 0.06666313] atol=2f-6
            @test only(p.output.b) ≈ -0.26894739f0 atol=1f-6
        else
            @test w1 ≈ Float32[0.25109404 -0.19993299; 0.20249090 -0.14075904] atol=1f-6
            @test w2 ≈ Float32[0.50222373 -0.12263768; 0.24145250 -0.36844736; 0.11362949 0.06677109] atol=2f-6
            @test only(p.output.b) ≈ -0.26267794f0 atol=1f-6
        end
        @test_throws ArgumentError SVM._optimize!(opt, p, (output=(b=[NaN32],),))
    end
end

@testset "Actor optimization groups" begin
    p = init_actor(Xoshiro(33), 6; hidden=(8, 6, 4), feature_dim=4, latent_dim=2)
    opt = SVM._optimizer(p, 2f-4; actor=true)
    @test opt.state.project.w isa SVM._AdamState
    @test all(c -> c.w isa SVM._AdamState, opt.state.cnn)
    for net in (opt.state.encoder, opt.state.motion, opt.state.decoder)
        @test net.hidden[1].affine.w isa SVM._AdamState
        @test net.output.w isa SVM._AdamState
        @test all(h -> h.affine.w isa SVM._MuonState, net.hidden[2:end])
        @test all(h -> h.affine.b isa SVM._AdamState && h.norm.w isa SVM._AdamState, net.hidden)
    end
    @test SVM._optimize!(opt, p, nothing) == 0
    @test_throws ArgumentError SVM._optimizer(p, 0)
end
