@testset "Sim2sim camera noise" begin
    camera = (body=0, pos=[0,0,0], pitch=0.0, width=87, height=58,
              focal=(47.464,53.465), center=(43.5,28.0), near=0.3, far=3.0)
    cam = DepthCamera((camera=camera, capsules=nothing))
    rng = SVM.Random.Xoshiro(42)
    normalize_pixel(d) = Float32((d - 0.3) / 2.7 - 0.5)
    flat = fill(normalize_pixel(1.0), 5046)
    # PyTorch bicubic align_corners=True on a 4×5 row-major lattice.
    field = SVM._blob_field(reshape(Float32.(1:20) ./ 10, 5, 4))
    @test field[[1,5,54,96,1022,2379,4245,5046]] ≈
        [0.1,0.11411465,0.34737933,0.14895023,0.63795328,0.95846564,1.73162162,2.0] atol=4e-6
    @test_throws ArgumentError DepthNoise(rng; edge_dropout=-0.1)
    @test_throws DimensionMismatch noisy_depth(rng, DepthNoise(rng), cam, flat[2:end])
    @test_throws ArgumentError noisy_depth(rng, DepthNoise(rng), cam, fill(NaN32,5046))

    quiet = DepthNoise(rng; pixel_std=0, offset_std=0, holes=false)
    @test noisy_depth(rng, quiet, cam, flat) ≈ flat
    noise = DepthNoise(rng; holes=false)
    img = noisy_depth(rng, noise, cam, flat)
    @test img isa Vector{Float32}
    @test img != noisy_depth(rng, noise, cam, flat)
    errors = (img .- flat) .* 2.7
    @test sum(errors) / length(errors) ≈ noise.offset atol=0.002
    @test sqrt(sum(abs2, errors .- noise.offset)/length(errors)) ≈ 0.03 atol=0.002
    @test noisy_depth(SVM.Random.Xoshiro(23), noise, cam, flat) ==
          noisy_depth(SVM.Random.Xoshiro(23), noise, cam, flat)
    @test maximum(noisy_depth(rng, noise, cam, fill(0.5f0, 5046))) > 0.5f0

    step = repeat([fill(normalize_pixel(1.0),43); fill(normalize_pixel(2.9),44)], 58)
    dropout = DepthNoise(rng; pixel_std=0, offset_std=0, edge_shuffle=0, edge_dropout=1, holes=false)
    dropped = reshape(noisy_depth(rng, dropout, cam, step),87,58)
    expected = reshape(copy(step),87,58)
    expected[43:44,4:55] .= 0.5f0
    @test dropped ≈ expected
    shuffle = DepthNoise(rng; pixel_std=0, offset_std=0, edge_shuffle=1, edge_dropout=0, holes=false)
    swapped = noisy_depth(rng, shuffle, cam, step)
    changed = findall(abs.(swapped .- step) .> 1f-5)
    @test !isempty(changed)
    @test all(i -> mod1(i,87) in 43:44, changed)
    @test all(i -> swapped[i] ≈ (step[1] + step[end] - step[i]), changed)

    blobs = DepthNoise(rng; pixel_std=0, offset_std=0, edge_shuffle=0, edge_dropout=0)
    lost = [count(==(0.5f0), noisy_depth(rng, blobs, cam, flat)) for _ in 1:512]
    @test sum(lost) / (512 * 5046) ≈ 0.013 atol=0.004
    @test 0.35 < count(>(0), lost) / 512 < 0.75
    background = fill(normalize_pixel(2.5),5046)
    @test noisy_depth(rng, blobs, cam, background) ≈ background
    @test flat == fill(normalize_pixel(1.0),5046)
end
