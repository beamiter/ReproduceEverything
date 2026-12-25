using Random: Xoshiro
using Statistics: mean
import Zygote

@testset "Motion and vision slots with a shared decoder" begin
    rng = Xoshiro(145)
    p = init_actor(rng, 12; hidden=(32, 24, 16, 8), feature_dim=8, latent_dim=4)
    h = randn(rng, Float32, 930, 4)
    d = rand(rng, Float32, 5046, 4)
    direction = Float32.((0:14) .== [0 6 8 11])
    goal = randn(rng, Float32, 12, 4)

    out = mixed_action(p, h, d, direction, goal)
    tracker = mixed_action(p, h, d, direction, goal; tracker_count=4)
    vision = mixed_action(p, h, d, direction, goal; tracker_count=0)
    # Independent CPU reference: upstream cf889b3f models.py MultiEncoderAE
    # (PyTorch 2.8). Copy these Julia 1.12 weights into torch Linear layers
    # and permute WHIO -> OIHW for Conv2d. Use identity normalization on the
    # supplied inputs, 50/50 motion/vision slots, and latent_bc_weight=0.1.
    diagonal = [out.action[i, i] for i in 1:4]
    @test diagonal ≈ Float32[0.6599957, 0.309059, -0.12775847, 0.05110709] atol=2f-5
    @test vec(out.aux) ≈ Float32[0, 0, 0.1560775, 0.31469074] atol=1f-5
    @test size(out.action) == (29, 4)
    @test size(out.aux) == (1, 4)
    @test out.action[:, 1:2] ≈ tracker.action[:, 1:2] atol=1f-5
    @test out.action[:, 3:4] ≈ vision.action[:, 3:4] atol=1f-5
    @test iszero(tracker.aux) && iszero(vision.aux) && iszero(out.aux[:, 1:2])

    policy = SVM.VisionPolicy(zeros(Float32, 93), ones(Float32, 93), p)
    for j in 3:4
        # The anchor target uses the motion goal of this robot, independent
        # of the motion goals assigned to the first two tracker slots.
        z = tanh.(SVM._policy_mlp(p.motion, goal[:, j]))
        history = reshape(h[:, j], 93, 10)
        cmd = argmax(direction[:, j]) - 1
        features = SVM.policy_features(policy, history, d[:, j], cmd)
        @test out.aux[j] ≈ mean(abs2, features.latent .- z) atol=1f-5
        @test out.action[:, j] ≈ policy_action(policy, history, d[:, j], cmd) atol=1f-5
    end

    # BC updates both the CNN and the latent head. It must never train the
    # tracker, decoder, or earlier states in a multi-step rollout.
    aux, bc = Zygote.withgradient(p, h, d, direction, goal) do q, state, image, cmd, target
        mean(mixed_action(q, state, image, cmd, target).aux)
    end
    @test aux > 0
    @test all(isnothing, bc[2:end])
    @test isnothing(bc[1].motion) && isnothing(bc[1].decoder)
    for grad in (bc[1].cnn[1].w, bc[1].project.w, bc[1].encoder.output.w)
        @test all(isfinite, grad) && !iszero(grad)
    end
    loss, (gp, gh) = Zygote.withgradient(p, h) do q, state
        y = mixed_action(q, state, d, direction, goal)
        mean(abs2, y.action) + 0.1f0 * mean(y.aux)
    end
    # Same scalar objective and selected reverse-mode derivatives in PyTorch.
    @test loss ≈ 0.22615942f0 atol=2f-6
    @test gp.motion.hidden[1].affine.w[29, 1] ≈ -0.00061514607f0 atol=2f-7
    @test gp.cnn[1].w[5, 5, 1, 13] ≈ -3.3187345f-5 atol=2f-8
    @test gp.encoder.hidden[1].affine.w[8, 937] ≈ -0.015474956f0 atol=2f-6
    @test gp.decoder.hidden[1].affine.w[31, 212] ≈ -0.18003407f0 atol=1f-5
    @test gh[669, 3] ≈ 0.0055341185f0 atol=2f-7
    for grad in (gp.motion.output.w, gp.encoder.output.w, gp.decoder.output.w,
                 gh[:, 1:2], gh[:, 3:4])
        @test all(isfinite, grad) && !iszero(grad)
    end
    @test_throws ArgumentError init_actor(rng, 0)
    @test_throws ArgumentError mixed_action(p, h, d, direction, goal; tracker_count=5)
    @test_throws DimensionMismatch mixed_action(p, h[1:end-1, :], d, direction, goal)
    @test_throws DimensionMismatch mixed_action(p, h, d, direction, goal[1:end-1, :])
end
