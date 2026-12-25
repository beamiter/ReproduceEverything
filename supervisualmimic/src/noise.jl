# Julia adaptation of SuperVisualMimic terrain/depth_noise.py and sim2sim._renoise.
# Copyright 2026 The SuperVisualMimic Authors. Licensed under Apache-2.0.

"""
    DepthNoise(rng; pixel_std=0.03, offset_std=0.03, edge_shuffle=0.9,
               edge_dropout=0.7, holes=true)

Draw one episode's image offset in metres. Reuse this object across control
steps and draw a new one at reset. As in the reference sim2sim rollout, the
mount itself stays fixed. Pixel noise, edge effects and holes change per frame.
"""
struct DepthNoise
    offset::Float32
    pixel_std::Float32
    edge_shuffle::Float32
    edge_dropout::Float32
    holes::Bool
end

function DepthNoise(rng::AbstractRNG; pixel_std=0.03, offset_std=0.03,
                    edge_shuffle=0.9, edge_dropout=0.7, holes=true)
    all(x -> isfinite(x) && x >= 0, (pixel_std, offset_std)) ||
        throw(ArgumentError("noise scales must be finite and nonnegative"))
    all(x -> 0 <= x <= 1, (edge_shuffle, edge_dropout)) ||
        throw(ArgumentError("edge probabilities must lie in [0,1]"))
    u = clamp(Float32(2 * rand(rng) - 1), -0.999999f0, 0.999999f0)
    offset = sqrt(2f0) * SpecialFunctions.erfinv(u) * Float32(offset_std)
    DepthNoise(offset, pixel_std, edge_shuffle, edge_dropout, holes)
end

# PyTorch bicubic interpolation with align_corners=true, a=-0.75 and replicated
# boundary samples. The two axes are independent, so precompute their weights.
function _cubic_weights(inputs, outputs)
    weights = zeros(Float32, outputs, inputs)
    for i in 1:outputs
        x = 1 + (i - 1) * (inputs - 1) / (outputs - 1)
        center = floor(Int, x)
        for j in center-1:center+2
            d = abs(x - j)
            w = d <= 1 ? (1.25*d - 2.25)*d^2 + 1 : -0.75*(d - 1)*(d - 2)^2
            weights[i, clamp(j, 1, inputs)] += w
        end
    end
    weights
end

const _BLOB_X = _cubic_weights(5, 87)
const _BLOB_Y = _cubic_weights(4, 58)
# Upstream DepthNoiseCfg's 0.013 quantile from 4096 seed-0, 4×5 standard
# normal lattices interpolated to 58×87 and sampled every 16 pixels.
const _BLOB_THRESHOLD = -1.827343225479126f0
_blob_field(lattice) = vec(_BLOB_X * lattice * transpose(_BLOB_Y))

function _noise_edges(rng, noise, metres, w, h, far)
    swaps, dropout = falses(w*h), falses(w*h)
    # Sobel gradients in metres. The outer three pixels are excluded from
    # edge detection, so all 3×3 neighborhoods below stay inside the image.
    @inbounds for v in 4:h-3, u in 4:w-3
        i = (v - 1) * w + u
        tl, tr = metres[i-w-1], metres[i-w+1]
        bl, br = metres[i+w-1], metres[i+w+1]
        gx = tr - tl + 2f0 * (metres[i+1] - metres[i-1]) + br - bl
        gy = bl - tl + 2f0 * (metres[i+w] - metres[i-w]) + br - tr
        magnitude = sqrt(gx*gx + gy*gy)
        chance = rand(rng, Float32)
        if magnitude > 1 && chance < noise.edge_shuffle
            for dy in -1:1, dx in -1:1
                swaps[i + dy*w + dx] = true
            end
        end
        dropout[i] = magnitude > 0.6f0 && chance < noise.edge_dropout
    end

    # Sample neighbors from the *original* image. Dropouts, in contrast,
    # test for nearby background in the *shuffled* image.
    shuffled = copy(metres)
    @inbounds for i in eachindex(swaps)
        if swaps[i]
            shuffled[i] = metres[i + rand(rng, -1:1)*w + rand(rng, -1:1)]
        end
    end
    @inbounds for i in eachindex(dropout)
        dropout[i] || continue
        background = false
        for dy in -1:1, dx in -1:1
            background |= shuffled[i + dy*w + dx] > 2.5f0
        end
        dropout[i] = background
    end
    shuffled[dropout] .= far
    shuffled
end

"""
    noisy_depth(rng, noise, camera, clean) -> Vector{Float32}

Add the sim2sim sensor effects to a delayed, normalized 58×87 image in
row-major order. As in training, the result may exceed the clean camera range.
"""
function noisy_depth(rng::AbstractRNG, noise::DepthNoise, camera::DepthCamera,
                     clean::AbstractVector)
    w, h = camera.width, camera.height
    (w, h) == (87, 58) && length(clean) == w*h ||
        throw(DimensionMismatch("expected a flattened 58×87 depth image"))
    Base.require_one_based_indexing(clean)
    all(isfinite, clean) || throw(ArgumentError("nonfinite clean depth"))
    span = camera.far - camera.near
    metres = Float32.((clean .+ 0.5) .* span .+ camera.near)
    if noise.edge_shuffle > 0 || noise.edge_dropout > 0
        metres = _noise_edges(rng, noise, metres, w, h, Float32(camera.far))
    end
    if noise.holes
        field = _blob_field(randn(rng, Float32, 5, 4))
        for i in eachindex(metres)
            if field[i] < _BLOB_THRESHOLD && 0.2f0 < metres[i] < 2f0
                metres[i] = camera.far
            end
        end
    end
    for i in eachindex(metres)
        d = metres[i] + randn(rng, Float32) * noise.pixel_std + noise.offset
        metres[i] = (d - camera.near) / span - 0.5
    end
    metres
end
