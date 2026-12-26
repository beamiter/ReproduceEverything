# One independent set of activations per walker. The weights are read-only
# during inference and can be shared by controllers for different episodes.
struct PPOBuffer
    net::Net
    x::Matrix{F}
    a::Matrix{F}
    b::Matrix{F}
    y::Matrix{F}
end

struct TDBuffer
    encoder::NTuple{2,TDMPC2.Layer}
    actor::NTuple{3,TDMPC2.Layer}
    x::Matrix{F}
    a::Matrix{F}
    latent::Matrix{F}
    b::Matrix{F}
    y::Matrix{F}
end

"""
    Controller(ppo::Policy)
    Controller(rise::Rise.Policy, td::TDMPC2.Model{2})

Allocate state and reusable inference buffers for one walker. Pass observations
in order to `action!(out, controller, obs, t)`. Use t=0 to start a new episode.
The TD constructor expects a residual gait checkpoint from scratch_td.jl.
"""
struct Controller{B}
    state::State
    rise::Rise.Policy
    buffer::B
end

Controller(p::Policy) = Controller(State(),p.rise,
    PPOBuffer(p.gait,zeros(F,32,2),zeros(F,64,2),zeros(F,64,2),zeros(F,3,2)))

function Controller(rise::Rise.Policy,m::TDMPC2.Model{2})
    m.name==Symbol("walker-walk") && isempty(m.embeddings) && m.width==24 && m.action_dim==6 ||
        throw(ArgumentError("Expected a single-task walker-walk residual model"))
    layer(l) = zeros(F,length(l.bias),1)
    Controller(State(),rise,TDBuffer(m.encoder,m.actor,zeros(F,24,1),layer(m.encoder[1]),
                                    layer(m.encoder[2]),layer(m.actor[2]),layer(m.actor[3])))
end

function residual!(buf::PPOBuffer,o,t)
    (;net,x,a,b,y) = buf
    features!(x,1,o,t)
    mul!(a,net.w[1],x)
    @fastmath a .= tanh.(a .+ net.b[1])
    mul!(b,net.w[2],a)
    @fastmath b .= tanh.(b .+ net.b[2])
    mul!(y,net.w[3],b)
    y .+= net.b[3]
end

# Replace the two foot cosines with the phase clock used during TD training.
function gait_input!(x,o,t)
    for j in 1:24
        x[j] = o[j]
    end
    x[7],x[13] = sincospi(2t/PERIOD)
    for k in (1,3,5,9,11)
        x[k] -= 0.9f0
    end
    x[15] = 3*(o[15]-1.2)
    x[16] *= 0.5f0
    x[17] = 0.5*(o[17]-1)
    x[18] *= 0.25f0
    for j in 19:24
        x[j] *= 0.12f0
    end
    x
end

function _layer!(y,l,x,simplex=false)
    mul!(y,l.weight',x)
    TDMPC2._activate!(l,y,simplex)
end

function residual!(buf::TDBuffer,o,t)
    (;encoder,actor,x,a,latent,b,y) = buf
    gait_input!(x,o,t)
    all(isfinite,x) || throw(ArgumentError("Nonfinite gait input"))
    _layer!(a,encoder[1],x)
    _layer!(latent,encoder[2],a,true)
    _layer!(a,actor[1],latent)
    _layer!(b,actor[2],a)
    _layer!(y,actor[3],b)
    # The final six logits set the exploration noise and are unused here.
    for i in 1:6
        y[i] = tanh(y[i])
    end
    y
end

"""Write six commands into a caller-owned Float64 vector. No simulator calls."""
function action!(out::AbstractVector{Float64},c::Controller,o::AbstractVector,t::Integer)
    length(out)==6 || throw(DimensionMismatch("Expected six motor commands"))
    length(o)==24 && all(isfinite,o) || throw(ArgumentError("Invalid walker observation"))
    Base.require_one_based_indexing(out,o)
    Base.mightalias(out,o) && throw(ArgumentError("Output and observation must not alias"))
    0<=t<500 || throw(ArgumentError("Decision must be in 0:499"))
    clock = Rise.gait_clock!(c.state,o,t)
    isnothing(clock) && return Rise.rise!(out,c.state,c.rise,o,t)
    control!(out,o,residual!(c.buffer,o,clock),clock)
end
