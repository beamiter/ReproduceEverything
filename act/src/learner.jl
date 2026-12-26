# Compact, trainable ACT variant. Each query predicts a patch of consecutive
# 14-D targets, keeping attention quadratic in the patch count, not the horizon.
import Random, Serialization

const _Parameters = Dict{Symbol,Matrix{Float32}}
mutable struct ScratchACT
    nfeatures::Int
    chunk::Int
    width::Int
    heads::Int
    latent::Int
    patch::Int
    residual_scale::Float32
    params::_Parameters
    first::_Parameters
    second::_Parameters
    step::Int
    rng::Random.Xoshiro
end

"""
    ScratchACT(nfeatures, chunk; width=24, heads=2, latent=4, patch=cld(chunk,8),
               residual_scale=0.1, skip=true, seed=0)

Initialize a compact ACT policy and its Adam state from a local RNG. Input
features and targets must already be standardized. The optional trainable
affine skip maps the observation directly to each action. The Transformer
predicts the remaining signal, scaled by `residual_scale`.
"""
function ScratchACT(nfeatures::Int, chunk::Int; width::Int=24, heads::Int=2,
                    latent::Int=4, patch::Int=cld(chunk,8), residual_scale::Real=0.1,
                    skip::Bool=true, seed::Integer=0)
    nfeatures > 0 && 1 <= chunk <= 300 && 1 <= patch <= chunk ||
        throw(ArgumentError("Expected positive feature count and 1 ≤ patch ≤ chunk ≤ 300"))
    width >= 4 && heads >= 1 && width % heads == 0 && latent > 0 ||
        throw(ArgumentError("Width must be ≥ 4 and divisible by heads, latent must be positive"))
    0 < Float32(residual_scale) < Inf || throw(ArgumentError("Invalid residual scale"))
    rng = Random.Xoshiro(seed)
    w = _Parameters()
    init(out, n, gain=1f0) = randn(rng, Float32, out, n) .* (gain/sqrt(Float32(n)))
    patches = cld(chunk, patch)
    for group in (:recognition, :encoder, :decoder, :cross)
        for part in (:_q, :_k, :_v, :_out)
            w[Symbol(group,part)] = init(width,width)
        end
        group === :decoder && continue  # one FFN after both decoder attention blocks
        w[Symbol(group,:_up)] = init(2width,width)
        w[Symbol(group,:_down)] = init(width,2width)
    end
    w[:class] = init(width,nfeatures+1)
    w[:action] = init(width,14patch)
    w[:positions] = init(width,patches,0.15f0)
    w[:posterior] = init(2latent,width,0.2f0)
    w[:state] = init(width,nfeatures+1)
    w[:latent] = init(width,latent+1)
    w[:queries] = init(width*patches,nfeatures+1)
    w[:output] = init(14patch,width)
    skip && (w[:skip] = init(14chunk,nfeatures+1,0.01f0))
    moments() = _Parameters(k=>zero(a) for (k,a) in w)
    ScratchACT(nfeatures,chunk,width,heads,latent,patch,Float32(residual_scale),
               w,moments(),moments(),0,rng)
end

# Each matrix column is one token. Feature normalization is affine-free.
function _ln(x)
    centered = x .- sum(x,dims=1) ./ size(x,1)
    invstd = 1f0 ./ sqrt.(sum(abs2,centered,dims=1) ./ size(x,1) .+ 1f-5)
    centered .*= invstd
    centered,invstd
end

function _ln_back(dy, y, invstd)
    avg = sum(dy,dims=1) ./ size(y,1)
    proj = sum(dy .* y,dims=1) ./ size(y,1)
    (dy .- avg .- y .* proj) .* invstd
end

function _ffn(w, name, x)
    h = tanh.(w[Symbol(name,:_up)] * x)
    y, invstd = _ln(x + w[Symbol(name,:_down)] * h)
    y, (;name,x,h,y,invstd)
end

function _ffn_back!(g, w, c, dy)
    du = _ln_back(dy,c.y,c.invstd)
    up, down = Symbol(c.name,:_up), Symbol(c.name,:_down)
    g[down] = du * c.h'
    dh = w[down]' * du
    dh .*= 1f0 .- c.h.^2
    g[up] = dh * c.x'
    du + w[up]' * dh
end

function _attend(m, name, x, memory, batch, valid_keys=nothing)
    w = m.params
    q = w[Symbol(name,:_q)] * x
    k = w[Symbol(name,:_k)] * memory
    v = w[Symbol(name,:_v)] * memory
    nq, nk = size(q,2)÷batch, size(k,2)÷batch
    d = m.width÷m.heads
    scale = inv(sqrt(Float32(d)))
    att = Matrix{Float32}(undef,nk,nq*m.heads*batch)
    ctx = similar(q)
    # Never mix examples in attention, even for the final partial minibatch.
    @views for b in 1:batch, h in 1:m.heads
        r = (h-1)*d+1:h*d
        t = (b-1)*nq+1:b*nq
        u = (b-1)*nk+1:b*nk
        i = ((b-1)*m.heads+h-1)*nq
        a = att[:,i+1:i+nq]
        mul!(a,k[r,u]',q[r,t],scale,0f0)
        if valid_keys !== nothing
            a[valid_keys[b]+1:end,:] .= -Inf32
        end
        for col in eachcol(a)
            top = maximum(col)
            col .= exp.(col .- top)
            col ./= sum(col)
        end
        mul!(ctx[r,t],v[r,u],a)
    end
    y, invstd = _ln(x + w[Symbol(name,:_out)] * ctx)
    y, (;name,x,memory,q,k,v,nq,nk,d,scale,batch,att,ctx,y,invstd)
end

function _attend_back!(g, m, c, dy)
    w = m.params
    name = c.name
    du = _ln_back(dy,c.y,c.invstd)
    out = Symbol(name,:_out)
    g[out] = du * c.ctx'
    dc = w[out]' * du
    dq,dk,dv = similar(c.q),similar(c.k),similar(c.v)
    da = Matrix{Float32}(undef,c.nk,c.nq)
    @views for b in 1:c.batch, h in 1:m.heads
        r = (h-1)*c.d+1:h*c.d
        t = (b-1)*c.nq+1:b*c.nq
        u = (b-1)*c.nk+1:b*c.nk
        i = ((b-1)*m.heads+h-1)*c.nq
        a = c.att[:,i+1:i+c.nq]
        mul!(dv[r,u],dc[r,t],a')
        mul!(da,c.v[r,u]',dc[r,t])
        for j in 1:c.nq
            shift = dot(da[:,j],a[:,j])
            da[:,j] .= a[:,j] .* (da[:,j] .- shift) .* c.scale
        end
        mul!(dq[r,t],c.k[r,u],da)
        mul!(dk[r,u],c.q[r,t],da')
    end
    Q,K,V = Symbol(name,:_q),Symbol(name,:_k),Symbol(name,:_v)
    g[Q] = dq * c.x'
    g[K] = dk * c.memory'
    g[V] = dv * c.memory'
    du + w[Q]'*dq, w[K]'*dk + w[V]'*dv
end

function _self_back!(g,m,cache,dy)
    dq,dkv = _attend_back!(g,m,cache,dy)
    dq + dkv
end

_augment(x) = vcat(x,ones(Float32,1,size(x,2)))

# Single CVAE encoder block. Valid partial patches retain their real coordinates.
# Fully padded patches are masked in attention. The caller zeros padded targets.
function _recognize(m, x, target, lengths, noise, latent_scale)
    w, batch = m.params, size(x,2)
    patches = cld(m.chunk,m.patch)
    width = m.width
    block = zeros(Float32,14*m.patch*patches,batch)
    block[1:14*m.chunk,:] .= target
    actions = reshape(block,14*m.patch,:)
    emb = reshape(w[:action]*actions,width*patches,batch)
    emb .+= vec(w[:positions])
    tokens = reshape(vcat(w[:class]*x,emb),width,:)
    valid = 1 .+ cld.(lengths,m.patch)
    feat, att = _attend(m,:recognition,tokens,tokens,batch,valid)
    encoded, ff = _ffn(w,:recognition,feat)
    cls = encoded[:,1:patches+1:end]
    params = w[:posterior]*cls
    mu = params[1:m.latent,:]
    logvar = params[m.latent+1:end,:]
    std = exp.(0.5f0 .* logvar)
    kl = 0.5f0 * sum(@. mu^2 + exp(logvar) - 1f0 - logvar) / batch
    z = latent_scale .* (mu .+ std .* noise)
    z, kl, (;att,ff,cls,mu,std,logvar,noise,latent_scale,actions,patches)
end

function _recognize_back!(g,m,c,x,dz,beta)
    batch = size(x,2)
    dz .*= c.latent_scale
    dmu = dz .+ (beta/batch) .* c.mu
    dlogvar = 0.5f0 .* (dz .* c.std .* c.noise .+ (beta/batch) .* (exp.(c.logvar) .- 1f0))
    dp = vcat(dmu,dlogvar)
    g[:posterior] = dp * c.cls'
    de = zero(c.ff.y)
    de[:,1:c.patches+1:end] .= m.params[:posterior]'*dp
    dt = _self_back!(g,m,c.att,_ffn_back!(g,m.params,c.ff,de))
    dt = reshape(dt,:,batch)
    g[:class] = dt[1:m.width,:]*x'
    demb = dt[m.width+1:end,:]
    g[:positions] = reshape(sum(demb,dims=2),m.width,:)
    g[:action] = reshape(demb,m.width,:)*c.actions'
end

function _decode(m,x,z)
    w, batch = m.params, size(x,2)
    za = _augment(z)
    tokens = reshape(vcat(w[:state]*x,w[:latent]*za),m.width,:)
    a, enc = _attend(m,:encoder,tokens,tokens,batch)
    memory, enc_ff = _ffn(w,:encoder,a)
    query = reshape(w[:queries]*x,m.width,:)
    b, dec = _attend(m,:decoder,query,query,batch)
    c, cross = _attend(m,:cross,b,memory,batch)
    hidden, dec_ff = _ffn(w,:cross,c)
    padded = reshape(w[:output]*hidden,:,batch)
    output = m.residual_scale .* padded[1:14*m.chunk,:]
    output, (;enc,enc_ff,dec,cross,dec_ff,za,hidden)
end

function _decode_back!(g,m,c,x,dy)
    w, batch = m.params,size(x,2)
    do_ = zeros(Float32,14*m.patch*cld(m.chunk,m.patch),batch)
    do_[1:14*m.chunk,:] .= m.residual_scale .* dy
    d = reshape(do_,14*m.patch,:)
    g[:output] = d * c.hidden'
    dh = w[:output]'*d
    du = _ffn_back!(g,w,c.dec_ff,dh)
    db, dm = _attend_back!(g,m,c.cross,du)
    dq = _self_back!(g,m,c.dec,db)
    g[:queries] = reshape(dq,:,batch)*x'
    dt = _self_back!(g,m,c.enc,_ffn_back!(g,w,c.enc_ff,dm))
    dt = reshape(dt,:,batch)
    g[:state] = dt[1:m.width,:]*x'
    dz = dt[m.width+1:end,:]
    g[:latent] = dz*c.za'
    (w[:latent]'*dz)[1:m.latent,:]
end

function _batch_gradient(m, obs, y, lengths, noise, beta, latent_scale, loss)
    x = _augment(obs)
    target = copy(reshape(y,14*m.chunk,:))
    for (i,n) in enumerate(lengths)
        target[14n+1:end,i] .= 0f0
    end
    z, kl, encoder = _recognize(m,x,target,lengths,noise,latent_scale)
    pred, decoder = _decode(m,x,z)
    if haskey(m.params,:skip)
        pred .+= m.params[:skip]*x
    end
    diff = pred-target
    for (i,n) in enumerate(lengths)
        diff[14n+1:end,i] .= 0f0
    end
    # The ACT objective averages over the entire horizon after masking padding.
    if loss === :l1
        recon = sum(abs,diff)/length(diff)
        dy = sign.(diff) ./ length(diff)
    else
        recon = sum(abs2,diff)/length(diff)
        dy = (2f0/length(diff)) .* diff
    end
    g = _Parameters()
    haskey(m.params,:skip) && (g[:skip] = dy*x')
    dz = _decode_back!(g,m,decoder,x,dy)
    _recognize_back!(g,m,encoder,x,dz,beta)
    (;loss=recon + beta*kl,recon,kl), g
end

function _adam_step!(m,g,lr)
    b1,b2 = 0.9f0,0.999f0
    isfinite(sum(a->sum(abs2,a),values(g))) || error("Nonfinite ACT gradient")
    m.step += 1
    alpha = lr / (1f0 - b1^m.step)
    vscale = inv(1f0 - b2^m.step)
    for (k,p) in m.params
        u,v,grad = m.first[k],m.second[k],g[k]
        @inbounds @simd for i in eachindex(p)
            u[i] = b1*u[i]+(1f0-b1)*grad[i]
            v[i] = b2*v[i]+(1f0-b2)*grad[i]^2
            p[i] -= alpha*u[i]/(sqrt(v[i]*vscale)+1f-8)
        end
    end
end

function _check_samples(m,X,Y)
    n = size(X,2)
    ndims(X) == 2 && size(X,1) == m.nfeatures && n > 0 ||
        throw(DimensionMismatch("Expected nfeatures × N observations"))
    size(Y) == (14,m.chunk,n) || throw(DimensionMismatch("Expected 14 × chunk × N targets"))
    all(t->isfinite(Float32(t)),X) && all(t->isfinite(Float32(t)),Y) ||
        throw(ArgumentError("Expected finite Float32 observations and targets"))
    n
end

"""
    train_epoch!(m, X, Y; batch_size=32, lr=1e-3, beta=1e-3, latent_scale=1,
                 valid_steps=nothing, loss=:mse)

Shuffle using the model RNG. Train every parameter using Adam, a reparameterized
latent and reconstruction plus beta times the KL divergence. X has one feature
column per example. Y is 14 × chunk × N. Set `valid_steps` to a vector of
unpadded lengths and `loss=:l1` for masked ACT L1 loss. Set `latent_scale=0`
for a final pass matching the deterministic deployment path. Returns per-example
averages and the number of optimizer updates performed by this call.
"""
function train_epoch!(m::ScratchACT,X,Y;batch_size::Int=32,lr::Real=1f-3,beta::Real=1f-3,
                      latent_scale::Real=1,valid_steps=nothing,loss::Symbol=:mse)
    n = _check_samples(m,X,Y)
    batch_size > 0 && 0 < Float32(lr) < Inf && 0 <= Float32(beta) < Inf &&
        0 <= Float32(latent_scale) < Inf || throw(ArgumentError("Invalid training hyperparameter"))
    loss in (:mse,:l1) || throw(ArgumentError("Expected :mse or :l1"))
    lengths = isnothing(valid_steps) ? fill(m.chunk,n) : valid_steps
    lengths isa AbstractVector{<:Integer} && length(lengths)==n && all(t->1<=t<=m.chunk,lengths) ||
        throw(ArgumentError("Expected one valid length in 1:chunk per example"))
    # The optional calibration is a fit to the current decoder only.
    delete!(m.params,:calibration)
    ids = Random.randperm(m.rng,n)
    total = recon = kl = 0.0
    for group in Iterators.partition(ids,batch_size)
        batch = length(group)
        z = randn(m.rng,Float32,m.latent,batch)
        info,g = _batch_gradient(m,Float32.(X[:,group]),Float32.(Y[:,:,group]),
                                 lengths[group],z,Float32(beta),Float32(latent_scale),loss)
        isfinite(info.loss) || error("Nonfinite ACT objective")
        _adam_step!(m,g,Float32(lr))
        total += batch*info.loss
        recon += batch*info.recon
        kl += batch*info.kl
    end
    (;loss=total/n,recon=recon/n,kl=kl/n,updates=cld(n,batch_size))
end

"""Predict a complete standardized action chunk using a zero latent vector."""
function predict_chunk(m::ScratchACT,obs::AbstractVector)
    length(obs) == m.nfeatures || throw(DimensionMismatch("Wrong observation dimension"))
    all(x->isfinite(Float32(x)),obs) || throw(ArgumentError("Nonfinite observation"))
    x = _augment(reshape(Float32.(obs),:,1))
    pred,cache = _decode(m,x,zeros(Float32,m.latent,1))
    if haskey(m.params,:skip)
        pred .+= m.params[:skip]*x
    end
    if haskey(m.params,:calibration)
        pred .+= m.params[:calibration] * _augment(reshape(cache.hidden,:,1))
    end
    reshape(pred,14,m.chunk)
end

"""
    fit_skip!(m, X, Y; ridge=1e-3, residual=false)

Fit only the affine skip to complete, unpadded training chunks by ridge regression.
With `residual=true`, fit the residual after deterministic Transformer inference.
Intended for initialization or final calibration. Adam moments are left unmodified.
"""
function fit_skip!(m::ScratchACT,X,Y;ridge::Real=1e-3,residual::Bool=false)
    haskey(m.params,:skip) || throw(ArgumentError("This policy has no skip projection"))
    n = _check_samples(m,X,Y)
    0 < ridge < Inf || throw(ArgumentError("Expected positive ridge regularization"))
    x = _augment(Float32.(X))
    target = Float64.(reshape(Y,:,n))
    if residual
        for r in Iterators.partition(1:n,64)
            prediction,_ = _decode(m,x[:,r],zeros(Float32,m.latent,length(r)))
            target[:,r] .-= prediction
        end
    end
    data = Float64.(x)
    gram = Symmetric(data*data' + Float64(ridge)*I)
    m.params[:skip] .= (target*data') / cholesky(gram)
    delete!(m.params,:calibration)
    m
end

"""
    fit_decoder!(m, X, Y; ridge=1e-3)

Calibrate the output on complete training chunks with the latent fixed to zero.
Fit a residual linear readout of the concatenated final decoder tokens, including
an intercept. This post-training stage has no direct observation input. It is
saved by save_learner and removed by the next train_epoch! or fit_skip! call.
"""
function fit_decoder!(m::ScratchACT,X,Y;ridge::Real=1e-3)
    n = _check_samples(m,X,Y)
    0 < ridge < Inf || throw(ArgumentError("Expected positive ridge regularization"))
    x = _augment(Float32.(X))
    target = Float64.(reshape(Y,:,n))
    if haskey(m.params,:skip)
        target .-= m.params[:skip]*x
    end
    hidden = ones(Float64,m.width*cld(m.chunk,m.patch)+1,n)
    for r in Iterators.partition(1:n,64)
        prediction, cache = _decode(m,x[:,r],zeros(Float32,m.latent,length(r)))
        target[:,r] .-= prediction
        hidden[1:end-1,r] .= reshape(cache.hidden,:,length(r))
    end
    # Use the smaller of the primal and dual ridge systems.
    λ = Float64(ridge)
    coef = if n < size(hidden,1)
        (target / cholesky(Symmetric(hidden'*hidden + λ*I))) * hidden'
    else
        (target * hidden') / cholesky(Symmetric(hidden*hidden' + λ*I))
    end
    m.params[:calibration] = Float32.(coef)
    m
end

"""Save a Julia-native checkpoint with Adam moments, shuffle RNG and arbitrary metadata."""
function save_learner(path::AbstractString,m::ScratchACT;metadata=nothing)
    mkpath(dirname(abspath(path)))
    mktempdir(dirname(abspath(path))) do dir
        tmp = joinpath(dir,"checkpoint")
        Serialization.serialize(tmp,(;format=:BimanualACT_v1,model=m,metadata))
        mv(tmp,path;force=true)
    end
    path
end

"""Resume a trusted Julia checkpoint from save_learner. Do not deserialize untrusted files."""
function load_learner(path::AbstractString)
    c = Serialization.deserialize(path)
    c isa NamedTuple && get(c,:format,nothing) === :BimanualACT_v1 &&
        get(c,:model,nothing) isa ScratchACT && haskey(c,:metadata) ||
        throw(ArgumentError("Invalid ScratchACT checkpoint"))
    (;model=c.model, metadata=c.metadata)
end
