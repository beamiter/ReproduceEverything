# NumPy's legacy RandomState: MT19937, masked rejection and polar Box-Muller.
# Initial conditions and diffusion noise deliberately have independent streams.
mutable struct LegacyRNG
    words::Vector{UInt32}
    pos::Int
    spare::Union{Nothing,Float64}
end

function LegacyRNG(seed::Integer)
    0 <= seed <= typemax(UInt32) || throw(ArgumentError("expected a UInt32 seed"))
    w = Vector{UInt32}(undef, 624)
    w[1] = seed
    for i in 2:624
        x = w[i-1]
        w[i] = 0x6c078965 * (x ⊻ (x >> 30)) + UInt32(i-1)
    end
    LegacyRNG(w, 625, nothing)
end

function nextword!(r::LegacyRNG)
    w = r.words
    if r.pos > 624
        for i in 1:624
            y = (w[i] & 0x80000000) | (w[mod1(i+1, 624)] & 0x7fffffff)
            w[i] = w[mod1(i+397, 624)] ⊻ (y >> 1) ⊻ (isodd(y) ? 0x9908b0df : 0x00000000)
        end
        r.pos = 1
    end
    x = w[r.pos]
    r.pos += 1
    x ⊻= x >> 11
    x ⊻= (x << 7) & 0x9d2c5680
    x ⊻= (x << 15) & 0xefc60000
    x ⊻ (x >> 18)
end

function uniform!(r)
    a, b = nextword!(r) >> 5, nextword!(r) >> 6
    (Float64(a) * 67108864 + b) / 9007199254740992
end

function gaussian!(r)
    if r.spare !== nothing
        x = r.spare
        r.spare = nothing
        return x
    end
    while true
        x, y = 2uniform!(r)-1, 2uniform!(r)-1
        s = x*x + y*y
        0 < s < 1 || continue
        f = sqrt(-2log(s) / s)
        r.spare = x * f
        return y * f
    end
end

"""Original uncorrected (pusher x,y, T x,y,angle) reset inputs for a test seed."""
function initial_pose(seed::Integer)
    r = LegacyRNG(seed)
    function draw(low, high)
        # Both intervals have a 9-bit rejection mask.
        while true
            x = Int(nextword!(r) & 0x000001ff)
            x < high - low && return x + low
        end
    end
    Float64[draw(50,450), draw(50,450), draw(100,400), draw(100,400), gaussian!(r)*2π - π]
end

"""Create a reproducible, per-episode diffusion noise source."""
noise_stream(seed::Integer) = LegacyRNG(seed)

"""Initial normal sample followed by 99 independent posterior noise draws."""
function sample_noise!(rng::LegacyRNG)
    noise = Array{Float32}(undef, 2, 10, 100)
    for i in eachindex(noise)
        noise[i] = gaussian!(rng)
    end
    noise
end
