# Validate caller-owned storage before sampling. Shared destinations would
# silently overwrite one another even if all candidate values were finite.
function _flow_buffers(model, opt, ema)
    arrays = AbstractArray[]
    function add!(x)
        eltype(x) <: AbstractFloat ||
            throw(ArgumentError("parameter and optimizer buffers must be floating-point"))
        any(y -> Base.mightalias(x,y), arrays) &&
            throw(ArgumentError("weights, moments and EMA must use independent storage"))
        push!(arrays, x)
    end
    for layer in model.layers
        add!(layer.W)
        add!(layer.b)
    end
    if opt !== nothing
        for state in opt.layers
            add!(state.mW)
            add!(state.vW)
            add!(state.mb)
            add!(state.vb)
        end
    end
    if ema !== nothing
        for layer in ema.layers
            add!(layer.W)
            add!(layer.b)
        end
    end
    return nothing
end

function _check_training_batch(model, x1, x0, xf, D, T, λ)
    !isempty(x1) && size(x1,2) == size(x0,2) == size(xf,2) ||
        throw(ArgumentError("expected nonempty data with aligned batch columns"))
    all(x -> eltype(x) <: Real && all(isfinite,x), (x1,x0,xf)) ||
        throw(ArgumentError("training data and conditions must be finite and real"))
    isfinite(λ) && λ >= 0 || throw(ArgumentError("λ_smooth must be finite and nonnegative"))
    if λ > 0
        D !== nothing && T !== nothing && D >= 2 && T >= 3 &&
            divrem(size(x1,1),D) == (T,0) ||
            throw(ArgumentError("smoothness requires D ≥ 2, T ≥ 3 and D*T rows"))
    end
    !isempty(model.layers) && model.time_emb_dim >= 2 && iseven(model.time_emb_dim) ||
        throw(ArgumentError("expected at least one layer and a positive even embedding width"))
    width = size(x1,1) + model.time_emb_dim + size(x0,1) + size(xf,1)
    for layer in model.layers
        width == size(layer.W,2) && size(layer.W,1) == length(layer.b) && !isempty(layer.b) ||
            throw(ArgumentError("incompatible layer dimensions"))
        all(isfinite,layer.W) && all(isfinite,layer.b) ||
            throw(ArgumentError("model parameters must be finite"))
        width = length(layer.b)
    end
    width == size(x1,1) || throw(ArgumentError("model output must match the data width"))
    return nothing
end

function _check_flow_optimizer(model, opt, ema, ema_τ)
    if opt !== nothing
        _check_adam_shapes(model, opt)
        _adam_parameters(; β1=opt.β1, β2=opt.β2, ε=opt.ε)
        _check_adam_precision(model, opt.β1, opt.β2, opt.ε)
        0 <= opt.step < typemax(Int) ||
            throw(ArgumentError("Adam step must allow a nonnegative, nonoverflowing next step"))
        for s in opt.layers
            all(isfinite, s.mW) && all(isfinite, s.mb) &&
                all(x -> isfinite(x) && x >= 0, s.vW) && all(x -> isfinite(x) && x >= 0, s.vb) ||
                throw(ArgumentError("Adam moments must be finite with nonnegative second moments"))
        end
    end
    if ema !== nothing
        0 < ema_τ <= 1 && isfinite(ema_τ) || throw(ArgumentError("ema_τ must be in (0, 1]"))
        _check_flow_shapes(ema, model)
        if ema_τ != 1
            all(l -> all(isfinite,l.W) && all(isfinite,l.b), ema.layers) ||
                throw(ArgumentError("soft updates require finite EMA parameters"))
        end
    end
    _flow_buffers(model, opt, ema)
end

# Apply a single L2 bound to all parameters. Normalize first so squaring
# very small or large components does not underflow or overflow the norm.
function _clip_flow_gradients!(gradients, limit)
    peak = 0.0
    for pair in gradients, g in pair
        all(isfinite, g) || throw(OverflowError("non-finite flow gradient"))
        limit === nothing || (peak = max(peak, maximum(abs,g)))
    end
    (limit === nothing || iszero(peak)) && return
    squared = sum(sum(x -> abs2(x/peak), g) for pair in gradients for g in pair)
    bound = limit / sqrt(squared)
    peak <= bound && return
    for pair in gradients, g in pair
        g .= (g ./ peak) .* bound
    end
end

# Every candidate is converted to its destination type before validation.
# This also catches overflow in narrower moment or EMA arrays.
function _queue_update!(pending, array, proposal)
    all(isfinite, proposal) || throw(OverflowError("non-finite flow update"))
    push!(pending, (array,proposal))
    return proposal
end

function _propose_sgd!(pending, p, gradient, lr)
    proposed = similar(p)
    proposed .= p .- eltype(p)(lr) .* gradient
    return _queue_update!(pending, p, proposed)
end

# g^2 can overflow before the second-moment weight is applied.
@inline function _weighted_square(weight, g)
    square = g*g
    return isfinite(square) ? weight*square : (weight*g)*g
end

@inline function _adam_value(p, m, v, rate, c1, c2, epsilon)
    numerator = rate * (m/c1)
    corrected = v/c2
    if isfinite(numerator) && isfinite(corrected)
        return p - numerator / (sqrt(corrected)+epsilon)
    end
    # The bias-corrected variance may be larger than the storage type,
    # even though its square root and the final update are representable.
    return _wide_adam_value(p, m, v, rate, c1, c2, epsilon)
end

@noinline function _wide_adam_value(p, m, v, rate, c1, c2, epsilon)
    S = promote_type(typeof(p),typeof(m),typeof(v))
    W = S <: Union{Float16,Float32} ? Float64 : BigFloat
    return S(W(p) - W(rate)*(W(m)/W(c1))/(sqrt(W(v)/W(c2))+W(epsilon)))
end

function _propose_adam!(pending, p, g, m, v, lr, opt)
    T = eltype(p)
    b1, b2, epsilon = T(opt.β1), T(opt.β2), T(opt.ε)
    step = opt.step + 1
    corr1, corr2 = 1 - b1^step, 1 - b2^step
    mnew, vnew, proposed = similar(m), similar(v), similar(p)
    mnew .= b1 .* m .+ (1-b1) .* g
    vnew .= b2 .* v .+ _weighted_square.(1-b2, g)
    _queue_update!(pending, m, mnew)
    _queue_update!(pending, v, vnew)
    proposed .= _adam_value.(p, mnew, vnew, T(lr), corr1, corr2, epsilon)
    return _queue_update!(pending, p, proposed)
end

function _propose_ema!(pending, target, source, rate)
    proposal = similar(target)
    if rate == 1
        copyto!(proposal, source)
    else
        τ = float(rate)
        proposal .= (1-τ) .* target .+ τ .* source
    end
    return _queue_update!(pending, target, proposal)
end

function _apply_flow_gradients!(model, gradients, lr, opt, ema, ema_τ)
    pending = Tuple{AbstractArray,AbstractArray}[]
    for i in eachindex(model.layers)
        layer = model.layers[i]
        gW, gb = gradients[i]
        if opt === nothing
            w = _propose_sgd!(pending, layer.W, gW, lr)
            b = _propose_sgd!(pending, layer.b, gb, lr)
        else
            state = opt.layers[i]
            w = _propose_adam!(pending, layer.W, gW, state.mW, state.vW, lr, opt)
            b = _propose_adam!(pending, layer.b, gb, state.mb, state.vb, lr, opt)
        end
        if ema !== nothing
            _propose_ema!(pending, ema.layers[i].W, w, ema_τ)
            _propose_ema!(pending, ema.layers[i].b, b, ema_τ)
        end
    end
    # Only validated buffers reach this point. Keep references held by the
    # caller valid, including references to pre-existing Adam moments.
    for (destination, candidate) in pending
        copyto!(destination, candidate)
    end
    opt === nothing || (opt.step += 1)
    return nothing
end
