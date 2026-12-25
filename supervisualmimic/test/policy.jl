@testset "Vision policy without downloaded assets" begin
    mktemp() do path, io
        write(io, "unrecognized graph")
        close(io)
        @test_throws ArgumentError load_policy(path)
    end

    # Sparse weights make all axes observable. The first filter samples the
    # pixel to the right, followed by two centred, stride-two convolutions.
    function tap(k, x, y)
        w = zeros(Float32, k, k, 1, 1)
        w[x, y, 1, 1] = 1
        (; w, b=zeros(Float32, 1))
    end
    function select(m, n, indices)
        w = zeros(Float32, m, n)
        for (i, j) in enumerate(indices)
            w[i, j] = 1
        end
        (; w, b=zeros(Float32, m))
    end
    cnn = (tap(5, 4, 3), tap(3, 2, 2), tap(3, 2, 2))
    project = select(128, 11*8, (1, 11*8))
    encoder = (hidden=(), output=select(32, 1073, (1, 2, 129, 143, 144, 1073)))
    decoder = (hidden=(), output=select(29, 962, (1, 2, 3, 4, 5, 6, 33, 962)))
    p = (; cnn, project, encoder, decoder)
    policy = SVM.VisionPolicy(ones(Float32, 93), fill(2f0, 93), p)
    history = ones(Float32, 93, 10)
    history[1, 1] = -1
    history[end, end] = 2
    depth = Float32.(1:5046) ./ 5046
    f = SVM.policy_features(policy, history, depth, 0)
    @test f.vision[1:2] == [depth[2], depth[82 + 56*87]]
    @test f.state == vec((history .- 1f0) ./ 2f0)
    @test f.latent[1:6] ≈ tanh.(Float32[f.vision[1], f.vision[2], 1, 0, -1, 0.5])
    y = policy_action(policy, history, depth, 14)
    @test y isa Vector{Float32} && length(y) == 29
    @test y[3:4] ≈ Float32[0, tanh(1f0)]
    @test y[7:8] == Float32[-1, 0.5]
    @test all(iszero, y[9:end])
    @test_throws ArgumentError policy_action(policy, history, depth, -1)
    @test_throws ArgumentError policy_action(policy, history, depth, 15)
    @test_throws ArgumentError policy_action(policy, history, fill(NaN32, 5046), 1)
    @test_throws DimensionMismatch policy_action(policy, history', depth, 1)
    @test_throws DimensionMismatch policy_action(policy, history, depth[2:end], 1)

    # Population variance, exact erf GELU, and independent batch columns.
    identity2 = select(2, 2, (1, 2))
    layer = (affine=identity2, norm=(w=ones(Float32, 2), b=zeros(Float32, 2)))
    mlp = (hidden=(layer,), output=identity2)
    z = SVM._policy_mlp(mlp, Float32[0 7; 2 7])
    @test z[:, 1] ≈ Float32[-0.15865567, 0.84133935] atol=2f-6
    @test iszero(z[:, 2])
end
