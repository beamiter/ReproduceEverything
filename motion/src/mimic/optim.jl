# Mixed Muon/Adam updates. Matrices in the middle of each MLP use Muon.
# Keep the input/output projections, normalization and biases on Adam.
function polar_update(g::AbstractMatrix{Float32})
    wide = size(g, 1) <= size(g, 2)
    x = (wide ? g : transpose(g)) ./ max(sqrt(sum(abs2, g)), 1f-7)
    for _ in 1:5
        gram = x * transpose(x)
        x = 3.4445f0 .* x .+ (-4.775f0 .* gram .+ 2.0315f0 .* (gram * gram)) * x
    end
    return wide ? x : transpose(x)
end

mutable struct MuonAdam
    step::Int
    moments::IdDict{Any,Tuple{Array{Float32},Array{Float32}}}
    hidden::Base.IdSet{Any}
end

function MuonAdam(networks...)
    hidden = Base.IdSet{Any}()
    for net in networks
        weights = [layer.weight for layer in values(net) if hasproperty(layer, :weight)]
        for w in weights[2:end-1]
            push!(hidden, w)
        end
    end
    return MuonAdam(0, IdDict(), hidden)
end

function leaves!(f, tree::NamedTuple, other)
    for key in keys(tree)
        leaves!(f, tree[key], other[key])
    end
end
leaves!(f, x::AbstractArray, y) = f(x, y)

function update!(opt::MuonAdam, params, grads, rate; actor=false)
    norm = sqrt(SM.gradient_energy(grads))
    isfinite(norm) && isfinite(rate) && rate > 0 || throw(DomainError((norm, rate)))
    opt.step += 1
    b1, b2 = 0.9f0, actor ? 0.95f0 : 0.999f0
    leaves!(params, grads) do p, grad
        isnothing(grad) && return
        g = grad ./ max(norm, 1f0)
        actor && clamp!(g, -0.1f0, 0.1f0)
        m, v = get!(opt.moments, p) do
            (zero(p), zero(p))
        end
        if p in opt.hidden
            @. m = 0.95f0 * m + 0.05f0 * g
            u = polar_update(0.05f0 .* g .+ 0.95f0 .* m)
            p .-= (rate * 0.2f0 * sqrt(Float32(maximum(size(p))))) .* u
        else
            @. m = b1 * m + (1f0 - b1) * g
            @. v = b2 * v + (1f0 - b2) * g^2
            a, b = 1f0 - b1^opt.step, 1f0 - b2^opt.step
            @. p -= rate * (m / a) / (sqrt(v / b) + 1f-8)
        end
    end
    return norm
end

function average!(target, source, decay)
    0 <= decay < 1 || throw(ArgumentError("invalid EMA decay"))
    leaves!(target, source) do a, b
        @. a = decay * a + (1f0 - decay) * b
    end
end

function small_output!(net)
    last = values(net)[end]
    last.weight .*= 0.01f0
    fill!(last.bias, 0f0)
end
