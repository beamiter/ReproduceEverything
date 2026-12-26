# Only the fixed little-endian, C-order, Blosc arrays of the v7 Zarr archive.
const ZARR_ROOT = "pusht/pusht_cchi_v7_replay.zarr/"

function read_samples(zip, name, T, width)
    prefix = ZARR_ROOT * name * "/"
    spec = JSON3.read(String(ZipArchives.zip_readentry(zip, prefix * ".zarray")))
    shape, chunks = collect(spec.shape), collect(spec.chunks)
    spec.zarr_format == 2 && spec.compressor.id == "blosc" && spec.order == "C" &&
        spec.dtype == (T == Float32 ? "<f4" : "<i8") && chunks[2:end] == shape[2:end] &&
        prod(shape[2:end]) == width || error("unexpected Zarr layout for $name")
    samples = Matrix{T}(undef, width, shape[1])
    buffer = Vector{T}(undef, prod(chunks))
    for start in 1:chunks[1]:shape[1]
        index = (start-1) ÷ chunks[1]
        suffix = string(index) * repeat(".0", length(shape)-1)
        data = ZipArchives.zip_readentry(zip, prefix * suffix)
        nbytes = ccall((:blosc_decompress_ctx, "libblosc.so.1"), Cint,
                       (Ptr{UInt8}, Ptr{Cvoid}, Csize_t, Cint), data,buffer,sizeof(buffer),1)
        nbytes == sizeof(buffer) || error("invalid chunk $name/$suffix")
        len = min(chunks[1], shape[1]-start+1)
        copyto!(samples, (start-1)*width+1, buffer, 1, len*width)
    end
    samples
end

"""Read the original 206 demonstrations without decoding RGB images. Requires libblosc.so.1."""
function demonstrations(path=DEMOS)
    Base.ENDIAN_BOM == 0x04030201 || error("expected a little-endian system")
    zip = verified_zip(path, DEMO_SHA)
    ends = vec(read_samples(zip, "meta/episode_ends", Int64, 1))
    poses = read_samples(zip, "data/state", Float32, 5)
    targets = read_samples(zip, "data/action", Float32, 2)
    points = read_samples(zip, "data/keypoint", Float32, 18)
    @assert size(poses,2) == size(targets,2) == size(points,2) == last(ends)
    obs = vcat(points, poses[1:2,:])
    (; poses, obs, targets, ends)
end

"""Replay demonstrated targets from seed i-1. Compare the recorded pre-action states."""
function replay(data, i::Integer)
    checkbounds(data.ends, i)
    first = i == 1 ? 1 : data.ends[i-1]+1
    last = data.ends[i]
    Table(i-1) do env
        initial_error = position_error = angle_error = point_error = peak = 0.
        for j in first:last
            measured = state(env)
            expected = @view data.poses[:,j]
            err = maximum(abs(measured[k]-expected[k]) for k in 1:4)
            j == first && (initial_error = err)
            position_error = max(position_error, err)
            # State recordings use angle mod 2π. Chipmunk retains winding.
            angle_error = max(angle_error, abs(rem2pi(measured[5]-expected[5], RoundNearest)))
            # Independent check of the local keypoint map on recorded poses.
            point_error = max(point_error, maximum(abs.(observe(Float64.(expected)) .- data.obs[:,j])))
            sample = step!(env, @view data.targets[:,j])
            peak = max(peak, sample.coverage)
        end
        (; seed=i-1, frames=last-first+1, initial_error, position_error, angle_error, point_error, best=peak, final=coverage(env))
    end
end

"""
Extract a ten-frame observation/action window. The one-based step is the
second frame in the window. The published sampler pads one leading and up
to seven trailing frames, never crossing episode boundaries.
"""
function sequence(data, episode::Integer, step::Integer)
    checkbounds(data.ends, episode)
    lo = episode == 1 ? 1 : data.ends[episode-1] + 1
    hi = data.ends[episode]
    1 <= step <= hi-lo || throw(ArgumentError("expected a nonterminal episode step"))
    indices = clamp.((lo+step-2):(lo+step+7), lo, hi)
    (; obs=data.obs[:,indices], action=data.targets[:,indices])
end

"""
Evaluate the DDPM epsilon-prediction loss and the exact gradient for the
output projection with frozen Transformer activations (dropout disabled).
"""
function noise_loss(p::Policy, window, t::Integer, noise)
    0 <= t < 100 || throw(ArgumentError("expected a timestep in 0:99"))
    size(noise) == size(window.action) == (2,10) || throw(DimensionMismatch("expected 2×10 noise and action"))
    size(window.obs) == (20,10) || throw(DimensionMismatch("expected 20×10 observations"))
    x0 = Float32.(window.action) .* p.act_scale .+ p.act_offset
    target = Float32.(noise)
    all(isfinite,x0) && all(isfinite,target) || throw(ArgumentError("non-finite input"))
    c = SCHEDULE[t+1]
    noisy = c.signal .* x0 .+ c.noise .* target
    b = buffers()
    condition!(b, p, @view window.obs[:,1:2])
    residual = denoise!(b, p, noisy, t) .- target
    loss = sum(abs2, residual)/length(residual)
    grad = (2f0/length(residual)) .* residual
    (; loss, weight_grad=grad * transpose(b.norm), bias_grad=vec(sum(grad; dims=2)))
end
