struct Affine
    w::Matrix{Float32}
    b::Vector{Float32}
end
struct Norm
    gain::Vector{Float32}
    bias::Vector{Float32}
end
struct Block
    self::Affine
    self_out::Affine
    query::Affine
    kv::Affine
    cross_out::Affine
    up::Affine
    down::Affine
    norm::NTuple{3,Norm}
end
struct Policy
    pos::Matrix{Float32}
    cond_pos::Matrix{Float32}
    action::Affine
    obs::Affine
    encode1::Affine
    encode2::Affine
    blocks::NTuple{8,Block}
    norm::Norm
    out::Affine
    obs_offset::Vector{Float32}
    obs_scale::Vector{Float32}
    act_offset::Vector{Float32}
    act_scale::Vector{Float32}
end

"""
Read the EMA parameter storages directly from the pinned PyTorch checkpoint.
The SHA binds the storage indices and shapes. No pickle code is executed.
"""
function load_policy(path=CHECKPOINT)
    zip = verified_zip(path, CHECKPOINT_SHA)
    function tensor(i, n)
        data = ZipArchives.zip_readentry(zip, "archive/data/$i")
        length(data) == 4n || error("wrong tensor size for storage $i")
        reinterpret.(Float32, ltoh.(reinterpret(UInt32, data)))
    end
    # PyTorch stores row-major [out,in] and [batch,time,features].
    linear(i, ni, no) = Affine(permutedims(reshape(tensor(i, ni*no), ni, no)), tensor(i+1, no))
    normlayer(i) = Norm(tensor(i, 256), tensor(i+1, 256))
    layers = ntuple(8) do j
        k = 189 + 18(j - 1)
        cross = linear(k+4, 256, 768)
        q = Affine(cross.w[1:256,:], cross.b[1:256])
        kv = Affine(cross.w[257:end,:], cross.b[257:end])
        Block(linear(k, 256, 768), linear(k+2, 256, 256), q, kv, linear(k+6, 256, 256),
              linear(k+8, 256, 1024), linear(k+10, 1024, 256),
              (normlayer(k+12), normlayer(k+14), normlayer(k+16)))
    end
    Policy(reshape(tensor(177, 2560), 256, 10), reshape(tensor(178, 768), 256, 3),
           linear(181, 2, 256), linear(183, 20, 256), linear(185, 256, 1024),
           linear(187, 1024, 256), layers, normlayer(333), linear(335, 256, 2),
           tensor(338, 20), tensor(339, 20), tensor(344, 2), tensor(345, 2))
end

function affine!(out, layer, x)
    mul!(out, layer.w, x)
    out .+= layer.b
end

function residual!(x, layer, input)
    mul!(x, layer.w, input, 1f0, 1f0)
    x .+= layer.b
end

function normalize!(out, layer::Norm, x)
    @inbounds for j in axes(x,2)
        avg = 0f0
        @simd for i in 1:256
            avg += x[i,j]
        end
        avg /= 256
        v = 0f0
        @simd for i in 1:256
            v += abs2(x[i,j] - avg)
        end
        r = inv(sqrt(v / 256 + 1f-5))
        @simd for i in 1:256
            out[i,j] = (x[i,j] - avg) * r * layer.gain[i] + layer.bias[i]
        end
    end
    out
end

# Four 64-dimensional heads. Each query sees its own action prefix, or
# the diffusion time plus at most the first two observations.
function attention!(out, q, k, v, score, cross)
    n = cross ? 3 : 10
    scores = @view score[1:n,:]
    for sample in 0:(size(q,2) ÷ 10 - 1), head in 0:3
        queries = (10sample+1):(10sample+10)
        keys = (n*sample+1):(n*sample+n)
        rows = (64head+1):(64head+64)
        @views mul!(scores, transpose(k[rows,keys]), q[rows,queries], 0.125f0, 0f0)
        @inbounds for j in 1:10
            last = min(n, j + cross)
            peak = -Inf32
            for i in 1:last
                peak = max(peak, scores[i,j])
            end
            total = 0f0
            for i in 1:last
                u = exp(scores[i,j] - peak)
                scores[i,j] = u
                total += u
            end
            for i in 1:last
                scores[i,j] /= total
            end
            for i in last+1:n
                scores[i,j] = 0
            end
        end
        @views mul!(out[rows,queries], v[rows,keys], scores)
    end
    out
end

# Reuse activations across the 100 denoising passes. Each plan owns its
# scratch space, so independent environments can share an immutable policy.
function buffers(batch=1)
    mat(n, t=10) = Matrix{Float32}(undef, n, t*batch)
    (; x=mat(256), norm=mat(256), attn=mat(256), score=zeros(Float32, 10, 10),
       qkv=mat(768), kv=mat(512,3), q=mat(256), mlp=mat(1024), eps=mat(2),
       cond=mat(256,3), hidden=mat(1024,3), memory=mat(256,3))
end

gelu(x::Float32) = 0.5f0 * x * (1f0 + ccall((:erff, Base.Math.libm), Float32, (Float32,), x / sqrt(2f0)))
mish(x) = x * tanh(max(x, 0f0) + log1p(exp(-abs(x))))
const FREQ = exp.(Float32.(0:127) .* Float32(-log(10000)/127))

function condition!(b, p, obs, index=1)
    size(obs) == (20, 2) || throw(DimensionMismatch("expected two 20-dimensional observations"))
    x = Float32.(obs) .* p.obs_scale .+ p.obs_offset
    all(isfinite, x) || throw(ArgumentError("non-finite observation"))
    slots = (3index-1):(3index)
    affine!(@view(b.cond[:,slots]), p.obs, x)
    @views b.cond[:,slots] .+= p.cond_pos[:,2:3]
end

function denoise!(b, p, noisy, t)
    for i in 1:128
        s, c = sincos(Float32(t)*FREQ[i])
        b.cond[i,1] = s + p.cond_pos[i,1]
        b.cond[128+i,1] = c + p.cond_pos[128+i,1]
    end
    for j in 4:3:size(b.cond,2)
        @views b.cond[:,j] .= b.cond[:,1]
    end
    affine!(b.hidden, p.encode1, b.cond)
    b.hidden .= mish.(b.hidden)
    affine!(b.memory, p.encode2, b.hidden)
    affine!(b.x, p.action, noisy)
    reshape(b.x, 256, 10, :) .+= p.pos
    for layer in p.blocks
        normalize!(b.norm, layer.norm[1], b.x)
        affine!(b.qkv, layer.self, b.norm)
        @views attention!(b.attn, b.qkv[1:256,:], b.qkv[257:512,:], b.qkv[513:768,:], b.score, false)
        residual!(b.x, layer.self_out, b.attn)
        normalize!(b.norm, layer.norm[2], b.x)
        affine!(b.q, layer.query, b.norm)
        affine!(b.kv, layer.kv, b.memory)
        @views attention!(b.attn, b.q, b.kv[1:256,:], b.kv[257:512,:], b.score, true)
        residual!(b.x, layer.cross_out, b.attn)
        normalize!(b.norm, layer.norm[3], b.x)
        affine!(b.mlp, layer.up, b.norm)
        b.mlp .= gelu.(b.mlp)
        residual!(b.x, layer.down, b.mlp)
    end
    normalize!(b.norm, p.norm, b.x)
    affine!(b.eps, p.out, b.norm)
end

"""Predict the DDPM noise for a normalized 2×10 action sequence and raw 20×2 observations."""
function denoise(p::Policy, obs, noisy, t::Integer)
    0 <= t < 100 || throw(ArgumentError("expected a timestep in 0:99"))
    size(noisy) == (2,10) || throw(DimensionMismatch("expected a 2×10 sample"))
    b = buffers()
    condition!(b, p, obs)
    denoise!(b, p, Float32.(noisy), t)
end

# diffusers 0.11.1 squaredcos_cap_v2, epsilon prediction, fixed_small variance.
function schedule()
    f(x) = cos((x + 0.008) / 1.008 * π / 2)^2
    beta = Float32[min(0.999, 1 - f(i/100)/f((i-1)/100)) for i in 1:100]
    alpha = 1f0 .- beta
    cumulative = Float32.(cumprod(Float64.(alpha)))
    map(1:100) do i
        a, prev = cumulative[i], i == 1 ? 1f0 : cumulative[i-1]
        (; signal=sqrt(a), noise=sqrt(1f0-a), original=sqrt(prev)*beta[i]/(1f0-a),
           current=sqrt(alpha[i])*(1f0-prev)/(1f0-a), sigma=sqrt((1f0-prev)/(1f0-a)*beta[i]))
    end
end
const SCHEDULE = schedule()

# Flatten only the token dimension for dense products. Attention resets its
# query/key ranges at every sample boundary, including when a task finishes.
function plan_batch(p::Policy, observations, noises; snapshots=nothing)
    n = length(observations)
    n == length(noises) && n >= 1 || throw(DimensionMismatch("invalid batch"))
    b = buffers(n)
    x = Matrix{Float32}(undef, 2, 10n)
    for i in 1:n
        noise = noises[i]
        size(noise) == (2,10,100) || throw(DimensionMismatch("expected 100 matrices of size 2×10"))
        all(isfinite, noise) || throw(ArgumentError("non-finite noise"))
        condition!(b, p, observations[i], i)
        @views x[:,10i-9:10i] .= noise[:,:,1]
    end
    isnothing(snapshots) || push!(snapshots, copy(x))
    for t in 99:-1:0
        eps = denoise!(b, p, x, t)
        c = SCHEDULE[t+1]
        for i in 1:n
            noise = noises[i]
            for j in 1:20
                k = 20(i-1) + j
                x0 = clamp((x[k] - c.noise * eps[k]) / c.signal, -1f0, 1f0)
                x[k] = c.original*x0 + c.current*x[k]
                if t > 0
                    x[k] += c.sigma * noise[j + (100-t)*20]
                end
            end
        end
        isnothing(snapshots) || push!(snapshots, copy(x))
    end
    (x .- p.act_offset) ./ p.act_scale
end

"""Sample all ten action targets. Execute columns 2:9, as in the official policy."""
plan(p::Policy, obs, noise::AbstractArray{<:Real,3}) = plan_batch(p, (obs,), (noise,))
plan(p::Policy, obs, rng::LegacyRNG) = plan(p, obs, sample_noise!(rng))

"""Record the initial noise, every normalized reverse sample and the final pixel targets."""
function plan_trace(p::Policy, obs, rng::LegacyRNG)
    snapshots = Matrix{Float32}[]
    actions = plan_batch(p, (obs,), (sample_noise!(rng),); snapshots)
    (; snapshots, actions)
end
