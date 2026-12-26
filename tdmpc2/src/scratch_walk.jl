"""
A walker-specific, model-free baseline for the Control Suite backend.
Train a get-up controller with CMA-ES, then use PPO with tied leg weights
for walking. The policy sees current observations, a clock and a posture
class from the get-up phase. No world, simulator handle or RNG enters it.
"""
module ScratchWalk

using ..TDMPC2: TDMPC2, World, ControlTask, step!, observe, reset!, pose
using LinearAlgebra, Random
import SHA

const F = Float32
const PERIOD = 14 # 0.70 seconds per right-left cycle

struct Net
    w::NTuple{3,Matrix{F}}
    b::NTuple{3,Vector{F}}
end

function Net(rng::AbstractRNG,out::Int)
    dims = (32,64,64,out)
    w = ntuple(3) do i
        scale = (i==3 ? 0.05f0 : 1.25f0)/sqrt(F(dims[i]))
        randn(rng,F,dims[i+1],dims[i]) .* scale
    end
    Net(w,ntuple(i->zeros(F,dims[i+1]),3))
end
arrays(p) = (p.w...,p.b...)

function forward(p::Net,x)
    a = p.w[1]*x
    @fastmath a .= tanh.(a .+ p.b[1])
    b = p.w[2]*a
    @fastmath b .= tanh.(b .+ p.b[2])
    y = p.w[3]*b
    y .+= p.b[3]
    y,a,b
end

# One pair of columns per decision. Present each leg as the first leg,
# swap the other limb's data in concert and offset its clock by half a cycle.
function features!(X,k,o,t)
    sn,cs = sincospi(2t/PERIOD)
    for (i,j,r,l,s) in ((2k-1,0,0,6,1),(2k,3,6,0,-1))
        X[1,i] = o[1]-0.5
        X[2,i] = o[2]
        for z in 3:8
            X[z,i] = o[z+r]
            X[z+6,i] = o[z+l]
        end
        X[15,i] = 2(o[15]-0.85)
        X[16,i] = 0.4o[16]
        X[17,i] = 0.5o[17]
        X[18,i] = 0.25o[18]
        for z in 0:2
            X[19+z,i] = 0.12o[19+j+z]
            X[22+z,i] = 0.12o[22-j+z]
        end
        X[25,i] = s*sn
        X[26,i] = s*cs
        # Relative joint sine from the parent and child orientation vectors.
        for z in 0:5
            c = 3+2z
            b = z%3==0 ? 1 : c-2
            X[27+z,i] = X[b+1,i]*X[c,i]-(X[b,i]+(b==1 ? 0.5f0 : 0f0))*X[c+1,i]
        end
    end
end

# The network learns residual torques over a periodic joint reference.
# Only the training loss uses the target foot separation. These fixed PD
# gains and sinusoidal joint targets are shared by both sides of the ablation.
control(o,z,t) = control!(Vector{Float64}(undef,6),o,z,t)
function control!(a,o,z,t)
    sn,cs = sincospi(2t/PERIOD)
    pitch = atan(o[2],o[1])
    for (k,sign) in ((0,1),(3,-1))
        i = 3+2k
        thigh = atan(o[i+1],o[i])
        shin = atan(o[i+3],o[i+2])
        foot = atan(o[i+5],o[i+4])
        hip = rem2pi(pitch-thigh,RoundNearest)
        knee = rem2pi(thigh-shin,RoundNearest)
        ankle = rem2pi(shin-foot,RoundNearest)
        lift = max(0.,-sn*sign)
        reach = cs*sign
        a[k+1] = z[k+1]+0.52*(0.12+0.27reach+0.35lift-hip)-0.025o[k+19]-0.43*(pitch-0.08)-0.015o[18]
        a[k+2] = z[k+2]+0.65*(-0.07-0.98lift-knee)-0.016o[k+20]+0.12
        a[k+3] = z[k+3]+0.38*(0.04+0.28lift-0.24reach-ankle)-0.008o[k+21]
    end
    clamp!(a,-1.,1.)
end

"""Return the six motor commands at zero-based decision t, using no simulator."""
function action(p::Net,o::AbstractVector,t::Integer)
    length(o)==24 && all(isfinite,o) || throw(ArgumentError("Invalid walker observation"))
    0<=t<500 || throw(ArgumentError("Decision must be in 0:499"))
    x = zeros(F,32,2)
    features!(x,1,o,t)
    control(o,first(forward(p,x)),t)
end

include("scratch_rise.jl")

"""Get-up parameters and a residual gait actor, with no runtime environment state."""
struct Policy
    gait::Net
    rise::Rise.Policy
end

Policy(gait::Net) = Policy(gait,Rise.Policy(map(zeros,Rise.SIZES)))
const State = Rise.State

"""Apply consecutive observations, starting with a fresh state and t=0."""
function action!(s::State,p::Policy,o::AbstractVector,t::Integer)
    length(o)==24 && all(isfinite,o) || throw(ArgumentError("Invalid walker observation"))
    0<=t<500 || throw(ArgumentError("Decision must be in 0:499"))
    Rise.action!(s,p.rise,o,t,(x,j)->action(p.gait,x,j))
end

include("scratch_controller.jl")

# Fixed layout, no Julia serialization. Check the length before allocating.
const HEADER = "WALKJL01"
const FILE_SIZE = 8 + 8*sum(Rise.SIZES) + 4*(64*32+64*64+3*64+64+64+3) + 32

function policy_bytes(p::Policy)
    io = IOBuffer()
    write(io,HEADER)
    for a in p.rise.params
        all(isfinite,a) || throw(ArgumentError("Nonfinite get-up parameter"))
        write(io,htol.(reinterpret(UInt64,a)))
    end
    for a in arrays(p.gait)
        all(isfinite,a) || throw(ArgumentError("Nonfinite walker parameter"))
        write(io,htol.(reinterpret(UInt32,a)))
    end
    data = take!(io)
    length(data)+32==FILE_SIZE || throw(ArgumentError("Invalid actor dimensions"))
    vcat(data,SHA.sha256(data))
end

function save_policy(path,p::Policy)
    data = policy_bytes(p)
    TDMPC2._atomic_write(path) do io
        write(io,data)
    end
end

function load_policy(path)
    filesize(path)==FILE_SIZE || error("Invalid walker policy length")
    data = read(path)
    SHA.sha256(view(data,1:FILE_SIZE-32))==data[end-31:end] || error("Invalid walker checksum")
    io = IOBuffer(data)
    read(io,8)==codeunits(HEADER) || error("Unknown walker policy format")
    rows = map(Rise.SIZES) do n
        raw = read!(io,zeros(UInt64,n))
        reinterpret(Float64,ltoh.(raw))
    end
    p = Net(Xoshiro(0),3)
    for a in arrays(p)
        raw = reinterpret(UInt32,a)
        read!(io,raw)
        raw .= ltoh.(raw)
        all(isfinite,a) || error("Invalid walker parameters")
    end
    Policy(p,Rise.Policy(rows))
end

"""One unmodified 500-decision episode, with one actor call and one step per decision."""
function rollout(p::Policy;seed=1,model="trained")
    digest = bytes2hex(SHA.sha256(policy_bytes(p)))
    w = World(ControlTask("walker-walk");seed)
    try
        observations,poses = [observe(w)],[pose(w)]
        actions = Vector{Float64}[]
        rewards = Float64[]
        controller = Controller(p)
        for t in 0:499
            # Recorded samples must keep independent ownership of their controls.
            a = action!(Vector{Float64}(undef,6),controller,observations[end],t)
            o,r = step!(w,a)
            push!(actions,a)
            push!(observations,o)
            push!(rewards,r)
            push!(poses,pose(w))
        end
        config = (policy_calls=length(actions),env_steps=w.steps,preview_steps=0,
                  official_weights=false,policy_sha256=digest)
        (;model,task=w.task.name,seed,steps=w.steps,mode="scratch",config,
          score=sum(rewards),observations,poses,actions,rewards)
    finally
        close(w)
    end
end

include("scratch_ppo.jl")
end
