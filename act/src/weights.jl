const Weights = Dict{String,Array{Float32}}
struct Policy
    name::Symbol
    w::Weights
    stats::Weights
    positions::Matrix{Float32}
end

# Safetensors stores row-major tensors. Reverse the axes when reading, retaining
# the original bytes for linear projections (input dimension varies fastest).
function tensors(file, digest)
    path = joinpath(ASSETS, file)
    valid(path,digest) || error("Missing or damaged $file. Run scripts/setup.jl")
    open(path) do io
        len = ltoh(read(io,UInt64))
        header = JSON3.read(String(read(io,Int(len))))
        start = position(io)
        result = Weights()
        for (key,spec) in pairs(header)
            key == :__metadata__ && continue
            spec.dtype == "F32" || error("Expected Float32 tensor")
            lo, hi = spec.data_offsets
            arr = Array{Float32}(undef, Tuple(reverse(Int.(spec.shape))))
            sizeof(arr) == hi-lo || error("Invalid tensor size")
            seek(io, start+lo)
            read!(io,arr)
            result[replace(String(key), r"^model\." => "")] = arr
        end
        result
    end
end

function spatial_positions(width=20, height=15)
    out = Matrix{Float32}(undef,512,width*height)
    for y in 1:height, x in 1:width, i in 0:127
        f = 10000f0^(i/128f0)
        for (offset,coord,side) in ((0,y,height),(256,x,width))
            angle = Float32(coord)/(side+1f-6)*Float32(2π)/f
            idx = (y-1)*width + x
            out[offset+2i+1,idx], out[offset+2i+2,idx] = sincos(angle)
        end
    end
    out
end

function load_policy(name::Symbol=:lerobot)
    haskey(MODEL_SHA,name) || throw(ArgumentError("Choose :lerobot or :original"))
    w = tensors("$name.safetensors", MODEL_SHA[name])
    if name == :lerobot
        stats = tensors("stats.safetensors", STATS_SHA)
    else
        w["encoder_1d_feature_pos_embed.weight"] = pop!(w,"encoder_robot_and_latent_pos_embed.weight")
        stats = Weights()
        for (dest, src) in (("observation.images.top","normalize_inputs.buffer_observation_images_top"),
                            ("observation.state","normalize_inputs.buffer_observation_state"),
                            ("action","unnormalize_outputs.buffer_action")), suffix in (".std",".mean")
            stats[dest*suffix] = w[src*suffix]
        end
    end
    # Convert OIHW kernels to matrices with contiguous (channel, x, y) input.
    for (k,t) in w
        ndims(t) == 4 || continue
        w[k] = reshape(permutedims(t,(3,1,2,4)), :, size(t,4))
    end
    positions = hcat(w["encoder_1d_feature_pos_embed.weight"], spatial_positions())
    Policy(name,w,stats,positions)
end

function normalize_input(p, key, x)
    μ, σ = vec(p.stats[key*".mean"]), vec(p.stats[key*".std"])
    (Float32.(x) .- μ) ./ (σ .+ 1f-8)
end
