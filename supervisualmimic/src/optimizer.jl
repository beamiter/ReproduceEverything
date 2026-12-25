# learners/learner_utils.py routes only interior Linear weights of each
# Sequential to Muon. CNNs, the image projection, biases, normalization
# parameters and input/output weights all use Adam.
mutable struct _AdamState{A}
    step::Int
    first::A
    second::A
end

struct _MuonState
    momentum::Matrix{Float32}
end

_optimizer_state(p::AbstractArray) = _AdamState(0, zero(p), zero(p))
_optimizer_state(p::Union{Tuple,NamedTuple}) = map(_optimizer_state, p)

function _optimizer_state(p::NamedTuple{(:hidden, :output)})
    hidden = ntuple(length(p.hidden)) do i
        h = p.hidden[i]
        if i == 1
            _optimizer_state(h)
        else
            affine = (w=_MuonState(zero(h.affine.w)), b=_optimizer_state(h.affine.b))
            (; affine, norm=_optimizer_state(h.norm))
        end
    end
    return (; hidden, output=_optimizer_state(p.output))
end

function _optimizer(params, lr; actor=false)
    0 < Float32(lr) < Inf32 || throw(ArgumentError("expected a positive finite learning rate"))
    return (state=_optimizer_state(params), lr=Float32(lr), actor=actor)
end

# PyTorch 2.15 Muon, using Float32 instead of bfloat16 on CPU. Transposing a
# tall matrix first keeps the Gram matrix on the smaller axis.
function _muon_direction(g)
    tall = size(g, 1) > size(g, 2)
    x = (tall ? transpose(g) : g) ./ max(sqrt(sum(abs2, g)), 1f-7)
    for _ in 1:5
        gram = x * transpose(x)
        update = -4.775f0 .* gram .+ 2.0315f0 .* (gram * gram)
        x = 3.4445f0 .* x .+ update * x
    end
    return tall ? transpose(x) : x
end

function _step_parameter!(state::_MuonState, p, g, opt)
    m = state.momentum
    @. m += 0.05f0 * (g - m)
    direction = _muon_direction(m .+ 0.05f0 .* (g .- m))  # Nesterov
    rate = opt.lr * 0.2f0 * sqrt(Float32(maximum(size(p))))
    # The decoupled weight decay uses the unadjusted rate.
    @. p = (1f0 - opt.lr * 0.1f0) * p - rate * direction
end

function _step_parameter!(state::_AdamState, p, g, opt)
    # Adam counts actual gradient updates separately for each parameter.
    state.step += 1
    beta2 = opt.actor ? 0.95 : 0.999
    b2, weight = Float32(beta2), Float32(1 - beta2)
    a = Float32(1 - 0.9^state.step)
    b = Float32(1 - beta2^state.step)
    m, v = state.first, state.second
    @. m += 0.1f0 * (g - m)
    @. v = b2 * v + weight * g^2
    @. p -= opt.lr * (m / a) / (sqrt(v / b) + 1f-8)
end

_grad_energy(::Nothing) = 0f0
_grad_energy(g::AbstractArray) = sum(abs2, g)
_grad_energy(g::Union{Tuple,NamedTuple}) = sum(_grad_energy, g; init=0f0)

function _step_tree!(state, params, grads, opt, scale)
    isnothing(grads) && return
    if grads isa AbstractArray
        bound = opt.actor ? 0.1f0 : Inf32
        g = clamp.(grads .* scale, -bound, bound)
        _step_parameter!(state, params, g, opt)
    else
        for (key, g) in pairs(grads)
            _step_tree!(state[key], params[key], g, opt, scale)
        end
    end
end

"""Clip by global L2 norm and then actor element value. Return the original norm."""
function _optimize!(opt, params, grads)
    total = sqrt(_grad_energy(grads))
    isfinite(total) || throw(ArgumentError("non-finite gradient norm"))
    scale = min(1f0, inv(total + 1f-6))
    _step_tree!(opt.state, params, grads, opt, scale)
    return total
end
