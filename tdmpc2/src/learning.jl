# Compact, single-task TD-MPC2 training. Layer weights keep the inference layout
# (input × output). A column is one batch element, with time outside the batch.
mutable struct Learner
    task::ControlTask
    model::Model{2}
    target::NTuple{2,NTuple{3,Layer}}
    grad::Model{2}
    first::Model{2}
    second::Model{2}
    rng::Xoshiro
    steps::Int
    scale::Float32
    lr::Float32
    discount::Float32
    tau::Float32
    entropy::Float32
    bc::Float32
    rho::Float32
end

_world_layers(m) = (m.encoder...,m.dynamics...,m.reward...,m.critics[1]...,m.critics[2]...)
_tensors(l::Layer) = (l.weight,l.bias,l.gain,l.offset)

function _clear!(m::Model)
    for layers in (_world_layers(m),m.actor), l in layers, x in _tensors(l)
        fill!(x,0f0)
    end
    m
end

"""
    Learner(task; seed=1, hidden=64, latent=32, lr=3e-4, discount=0.99,
            tau=0.01, entropy=1e-4, bc=0, rho=0.5)

Initialize a policy, encoder, dynamics, reward and two critics without a
checkpoint. `learner.model` is usable with `prior`, `plan!` and `rollout`.
Set `bc` above zero only for replay containing demonstration actions.
"""
function Learner(t::ControlTask;seed=1,hidden::Int=64,latent::Int=32,lr=3f-4,
                 discount=0.99f0,tau=0.01f0,entropy=1f-4,bc=0f0,rho=0.5f0)
    hidden>=2 && latent>0 && latent%8==0 || throw(ArgumentError("Invalid hidden or latent width"))
    lr,discount,tau,entropy,bc,rho = Float32.((lr,discount,tau,entropy,bc,rho))
    0<lr<Inf && 0<=discount<=1 && 0<tau<=1 && 0<=entropy<Inf && 0<=bc<Inf && 0<=rho<=1 ||
        throw(ArgumentError("Invalid learning parameters"))
    rng = Xoshiro(seed)
    function layer(d,h;norm=true,zero=false)
        W = zero ? zeros(Float32,d,h) : 0.02f0 .* randn(rng,Float32,d,h)
        Layer(W,zeros(Float32,h),norm ? ones(Float32,h) : Float32[],
              norm ? zeros(Float32,h) : Float32[])
    end
    block(d,h;norm=false,zero=false) =
        (layer(d,hidden),layer(hidden,hidden),layer(hidden,h;norm,zero))
    dim = latent+t.act
    m = Model(Symbol(t.name),t.obs,t.act,zeros(Float32,0,0),
              (layer(t.obs,hidden),layer(hidden,latent)),
              block(dim,latent;norm=true),block(dim,101;zero=true),
              block(latent,2t.act),ntuple(_->block(dim,101;zero=true),2))
    g = _clear!(deepcopy(m))
    Learner(t,m,deepcopy(m.critics),g,deepcopy(g),deepcopy(g),rng,0,1f0,
            lr,discount,tau,entropy,bc,rho)
end

# Forward caches for the small MLPs. Save normalized activations before the
# learnable affine transform, so backward also works when a gain is zero.
struct _Activations
    x::Matrix{Float32}
    normal::Matrix{Float32}
    invstd::Vector{Float32}
    y::Matrix{Float32}
    simplex::Bool
end

function _tracked(l::Layer,x::Matrix{Float32},simplex::Bool)
    y = l.weight' * x
    y .+= l.bias
    if isempty(l.gain)
        return _Activations(x,Matrix{Float32}(undef,0,0),Float32[],y,false)
    end
    normal = similar(y)
    invstd = Vector{Float32}(undef,size(y,2))
    for (j,col) in enumerate(eachcol(y))
        μ = sum(col)/length(col)
        v = sum(u->abs2(u-μ),col)/length(col)
        s = inv(sqrt(v+1f-5))
        invstd[j] = s
        @inbounds for i in eachindex(col)
            n = normal[i,j] = (col[i]-μ)*s
            u = n*l.gain[i]+l.offset[i]
            col[i] = simplex ? u : mish(u)
        end
    end
    simplex && simnorm!(y)
    _Activations(x,normal,invstd,y,simplex)
end

function _trace(layers::NTuple{2,Layer},x::Matrix{Float32})
    a = _tracked(layers[1],x,false)
    (a,_tracked(layers[2],a.y,true))
end

function _trace(layers::NTuple{3,Layer},x::Matrix{Float32};simplex=false)
    a = _tracked(layers[1],x,false)
    b = _tracked(layers[2],a.y,false)
    (a,b,_tracked(layers[3],b.y,simplex))
end

@inline function _mish_prime(x)
    a = exp(x)
    u = 1f0-2f0/(2f0+a*(2f0+a))
    u+x*(1f0-u*u)*(1f0-inv(1f0+a))
end

function _simplex_backward!(dy,y)
    @inbounds for base in 0:8:length(y)-1
        center = 0f0
        for i in base+1:base+8
            center += dy[i]*y[i]
        end
        for i in base+1:base+8
            dy[i] = y[i]*(dy[i]-center)
        end
    end
end

# Consume dy in place. Passing nothing for g differentiates with respect to
# the input only, which keeps actor gradients out of both critics.
function _back!(g,l::Layer,c::_Activations,dy::Matrix{Float32})
    h,n = size(dy)
    if !isempty(l.gain)
        c.simplex && _simplex_backward!(dy,c.y)
        @inbounds for j in 1:n
            m = s = 0f0
            for i in 1:h
                u,d = c.normal[i,j],dy[i,j]
                if !c.simplex
                    d *= _mish_prime(u*l.gain[i]+l.offset[i])
                end
                if !isnothing(g)
                    g.gain[i] += d*u
                    g.offset[i] += d
                end
                v = dy[i,j] = d*l.gain[i]
                m += v
                s += v*u
            end
            m /= h
            s /= h
            for i in 1:h
                dy[i,j] = c.invstd[j]*(dy[i,j]-m-s*c.normal[i,j])
            end
        end
    end
    if !isnothing(g)
        mul!(g.weight,c.x,dy',1f0,1f0)
        @inbounds for j in 1:n, i in 1:h
            g.bias[i] += dy[i,j]
        end
    end
    l.weight * dy
end

function _reverse!(grads,layers,traces,dy)
    for i in length(layers):-1:1
        dy = _back!(isnothing(grads) ? nothing : grads[i],layers[i],traces[i],dy)
    end
    dy
end

# Each symlog target linearly interpolates between adjacent bins. Compute the
# cross-entropy from logits and its gradient without a dense target tensor.
function _twohot_ce(logits,targets,weights)
    delta = similar(logits)
    loss = 0f0
    @inbounds for j in axes(logits,2)
        x = targets[j]
        u = clamp(copysign(log1p(abs(x)),x)*5f0+51f0,1f0,101f0)
        k = min(floor(Int,u),100)
        f = u-k
        m = maximum(view(logits,:,j))
        total = 0f0
        for i in 1:101
            p = delta[i,j] = exp(logits[i,j]-m)
            total += p
        end
        w = weights[j]
        loss += w*(log(total)+(1f0-f)*(m-logits[k,j])+f*(m-logits[k+1,j]))
        for i in 1:101
            delta[i,j] *= w/total
        end
        delta[k,j] -= w*(1f0-f)
        delta[k+1,j] -= w*f
    end
    loss,delta
end

# Derivative of symexp(sum(softmax(logits) .* bins)) for each sample.
function _decode_derivative(logits)
    delta = similar(logits)
    values = Vector{Float32}(undef,size(logits,2))
    @inbounds for j in axes(logits,2)
        m = maximum(view(logits,:,j))
        s = u = 0f0
        for i in 1:101
            p = delta[i,j] = exp(logits[i,j]-m)
            s += p
            u += p*((i-51)/5f0)
        end
        u /= s
        values[j] = copysign(expm1(abs(u)),u)
        scale = exp(abs(u))/s
        for i in 1:101
            delta[i,j] *= scale*((i-51)/5f0-u)
        end
    end
    values,delta
end

function _adam_array!(x,g,m,v,clip,α,β,ϵ)
    @inbounds @simd for i in eachindex(x)
        d = g[i]*clip
        m[i] += 0.1f0*(d-m[i])
        v[i] += 0.001f0*(d*d-v[i])
        x[i] -= α*m[i]/(sqrt(β*v[i])+ϵ)
    end
end

function _adam!(l::Learner,actor::Bool)
    parts(m) = actor ? m.actor : _world_layers(m)
    layers,g,m,v = parts.((l.model,l.grad,l.first,l.second))
    norm = sqrt(sum(sum(sum(abs2,x) for x in _tensors(layer)) for layer in g))
    isfinite(norm) || throw(ArgumentError("Nonfinite gradient"))
    clip = 20f0/max(20f0,norm)
    α = l.lr/(1f0-0.9f0^(l.steps+1))
    β = inv(1f0-0.999f0^(l.steps+1))
    ϵ = actor ? 1f-5 : 1f-8
    for i in eachindex(layers)
        rate = !actor && i<=2 ? α*0.3f0 : α
        for (x,d,m1,m2) in zip(_tensors(layers[i]),_tensors(g[i]),_tensors(m[i]),_tensors(v[i]))
            _adam_array!(x,d,m1,m2,clip,rate,β,ϵ)
        end
    end
    norm
end

function _ema!(l)
    for j in 1:2, i in 1:3
        for (dest,src) in zip(_tensors(l.target[j][i]),_tensors(l.model.critics[j][i]))
            @. dest += l.tau*(src-dest)
        end
    end
end

function _bootstrap(l,nextz,rewards,terminal,training)
    noise = training ? randn(l.rng,Float32,l.task.act,size(nextz,2)) : nothing
    action = prior(l.model,l.task,nextz;noise)
    x = vcat(nextz,action)
    q1,q2 = map(q->decode_logits(mlp(q,x)),l.target)
    target = @. rewards + l.discount*min(q1,q2)
    if !isnothing(terminal)
        for i in eachindex(target)
            terminal[i]==1 && (target[i] = rewards[i])
        end
    end
    target
end

# Explicit, optional auxiliary loss for demonstration data. The prediction at
# each step uses that observation's encoding, never a teacher latent or action.
function _clone_loss!(l,z,a,training)
    net = _trace(l.model.actor,z)
    d = size(a,1)
    mean = tanh.(net[end].y[1:d,:])
    diff = mean .- a
    loss = sum(abs2,diff)/length(a)
    if training
        delta = zero(net[end].y)
        @views delta[1:d,:] .= (2f0*l.bc/length(a)) .* diff .* (1f0 .- mean.^2)
        return loss,_reverse!(l.grad.actor,l.model.actor,net,delta)
    end
    loss,nothing
end

function _world_loss!(l,obs,a,r,terminal,b,h,training)
    n = b*h
    m,g = l.model,l.grad
    enc = _trace(m.encoder,obs)
    real = enc[end].y
    d = size(real,1)
    nextz = real[:,b+1:end]
    targets = _bootstrap(l,nextz,r,terminal,training)
    z = similar(real)
    @views z[:,1:b] .= real[:,1:b]
    inputs = Matrix{Float32}(undef,d+size(a,1),n)
    steps = Vector{NTuple{3,_Activations}}(undef,h)
    weights = Vector{Float32}(undef,n)
    for t in 1:h
        k = (t-1)*b+1:t*b
        weights[k] .= l.rho^(t-1)/n
        x = vcat(z[:,k],a[:,k])
        inputs[:,k] .= x
        steps[t] = _trace(m.dynamics,x;simplex=true)
        z[:,t*b+1:(t+1)*b] .= steps[t][end].y
    end

    diff = z[:,b+1:end] .- nextz
    consistency = sum(abs2.(diff) .* weights')/d
    rew = _trace(m.reward,inputs)
    reward,delta = _twohot_ce(rew[end].y,r,weights)
    dinputs = training ? _reverse!(g.reward,m.reward,rew,delta .*= 0.1f0) : nothing
    value = 0f0
    for j in 1:2
        q = _trace(m.critics[j],inputs)
        ce,qdelta = _twohot_ce(q[end].y,targets,weights)
        value += 0.5f0*ce
        if training
            dinputs .+= _reverse!(g.critics[j],m.critics[j],q,qdelta .*= 0.05f0)
        end
    end
    bc,dclone = l.bc>0 ? _clone_loss!(l,real[:,1:n],a,training) : (0f0,nothing)
    if training
        # Backpropagate through the entire latent rollout. Stop gradients at the
        # target encodings and bootstraps, including the sampled target actions.
        dz = zero(z)
        @views dz[:,1:n] .= dinputs[1:d,:]
        @views dz[:,b+1:end] .+= (40f0/d) .* diff .* weights'
        for t in h:-1:1
            k = (t-1)*b+1:t*b
            dx = _reverse!(g.dynamics,m.dynamics,steps[t],dz[:,t*b+1:(t+1)*b])
            @views dz[:,k] .+= dx[1:d,:]
        end
        denc = zero(real)
        @views denc[:,1:b] .= dz[:,1:b]
        if !isnothing(dclone)
            @views denc[:,1:n] .+= dclone
        end
        _reverse!(g.encoder,m.encoder,enc,denc)
    end
    loss = 20f0*consistency+0.1f0*(reward+value)+l.bc*bc
    (;loss,consistency,reward,value,bc),z
end

function _qscale!(l,q)
    vals = sort(q)
    function quantile(f)
        u = (length(vals)-1)*f+1
        i = floor(Int,u)
        vals[i]+(u-i)*(vals[min(i+1,end)]-vals[i])
    end
    width = max(1f0,quantile(0.95f0)-quantile(0.05f0))
    l.scale += l.tau*(width-l.scale)
end

function _policy_loss!(l,z,b,h,training)
    actor = _trace(l.model.actor,z)
    raw = actor[end].y
    d,n = l.task.act,size(z,2)
    s = tanh.(raw[d+1:end,:])
    logstd = @. -10f0 + 6f0*(s+1f0)
    noise = training ? randn(l.rng,Float32,d,n) : zeros(Float32,d,n)
    perturb = exp.(logstd) .* noise
    a = tanh.(raw[1:d,:] .+ perturb)
    x = vcat(z,a)
    q = zeros(Float32,n)
    da = zero(a)
    for head in l.model.critics
        net = _trace(head,x)
        vals,delta = _decode_derivative(net[end].y)
        q .+= vals .* 0.5f0
        if training
            dx = _reverse!(nothing,head,net,delta)
            @views da .+= dx[end-d+1:end,:] .* 0.5f0
        end
    end
    training && _qscale!(l,q[1:b])
    # The upstream scaled entropy simplifies to -action_dim times the
    # pre-squash Gaussian log probability (the squash correction cancels).
    delta = zero(raw)
    objective = 0f0
    @inbounds for j in 1:n
        w = l.rho^((j-1)÷b)/n
        objective -= w*q[j]/l.scale
        for i in 1:d
            ent = 0.5f0*noise[i,j]^2+logstd[i,j]+0.9189385f0
            objective -= w*l.entropy*d*ent
            du = -(w/l.scale)*da[i,j]*(1f0-a[i,j]^2)
            delta[i,j] = du
            delta[i+d,j] = (du*perturb[i,j]-w*l.entropy*d)*6f0*(1f0-s[i,j]^2)
        end
    end
    training && _reverse!(l.grad.actor,l.model.actor,actor,delta)
    objective
end

function _learn!(l::Learner,obs,actions,rewards,terminal,training)
    ndims(actions)==3 || throw(DimensionMismatch("Expected a 3D action tensor"))
    d,b,h = size(actions)
    t = l.task
    d==t.act && b>0 && h>0 && size(obs)==(t.obs,b,h+1) && size(rewards)==(b,h) ||
        throw(DimensionMismatch("Inconsistent observation, action or reward dimensions"))
    if !isnothing(terminal)
        size(terminal)==(b,h) || throw(DimensionMismatch("Expected a batch × horizon mask"))
        all(x->x==0||x==1,terminal) || throw(ArgumentError("Expected a binary mask"))
        any(!iszero,view(terminal,:,1:h-1)) &&
            throw(ArgumentError("Replay sequences cannot cross terminal transitions"))
    end
    x = Matrix{Float32}(reshape(obs,t.obs,:))
    a = Matrix{Float32}(reshape(actions,d,:))
    r = Float32.(vec(rewards))
    all(isfinite,x) && all(isfinite,r) && all(v->-1<=v<=1,a) ||
        throw(ArgumentError("Expected finite samples and controls in [-1,1]"))
    training && _clear!(l.grad)
    losses,z = _world_loss!(l,x,a,r,terminal,b,h,training)
    gradnorm = training ? _adam!(l,false) : 0f0
    policy = _policy_loss!(l,z,b,h,training)
    if training
        _adam!(l,true)
        _ema!(l)
        l.steps += 1
    end
    (;losses...,policy,gradnorm)
end

"""
    update!(learner, obs, actions, rewards; terminal=nothing)

Perform one world-model and actor update. Each sequence is contiguous within
one episode. The shapes are (obs_dim, B, H+1), (act_dim, B, H), and (B, H)
for rewards and the optional terminal mask. True terminals suppress bootstrap,
time-limit truncations do not. The reported loss excludes the separate policy
objective and includes any explicitly enabled cloning penalty.
"""
update!(l::Learner,obs,actions,rewards;terminal=nothing) =
    _learn!(l,obs,actions,rewards,terminal,true)

"""Deterministic validation with policy noise fixed to zero, leaving learner state unchanged."""
evaluate_loss(l::Learner,obs,actions,rewards;terminal=nothing) =
    _learn!(l,obs,actions,rewards,terminal,false)
