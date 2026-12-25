# RPL's PPO-MA teacher. Each of the two bodies owns its actor, value
# function and Gaussian scales. The lower body includes all three waist DOFs.
struct Expert{L,U}
    lower::L
    upper::U
end

function _make_expert(getarray, hidden)
    function layer(key, dims, nout, fan_in)
        limit = inv(sqrt(Float32(fan_in)))
        return (w=getarray(key*".weight",dims,limit), b=getarray(key*".bias",(nout,),limit))
    end
    function network(key, n, m, lower)
        cnn = lower ? (layer(key*".cnn.0",(4,4,1,16),16,16),
                       layer(key*".cnn.2",(4,4,16,16),16,256)) : ()
        dims = (n + (lower ? 128 : 0), hidden..., m)
        mlp = ntuple(length(dims)-1) do i
            layer(key*".mlp.$(2i-2)",(dims[i+1],dims[i]),dims[i+1],dims[i])
        end
        return (; cnn, mlp)
    end
    function body(key, n, lower)
        sigma = getarray(key*".std",(n,),nothing)
        all(>(0),sigma) || throw(ArgumentError("nonpositive action standard deviation"))
        actor = (net=network(key*".actor",575,n,lower), std=sigma)
        return (; actor, critic=network(key*".critic",620,1,lower))
    end
    return Expert(body("lower",15,true),body("upper",14,false))
end

"""Initialise two independent PPO actor–critic pairs with PyTorch-style fan-in bounds."""
function random_expert(rng=Random.default_rng(); hidden=(512,256,256,128))
    all(x -> x isa Int && x > 0, hidden) || throw(ArgumentError("invalid hidden dimensions"))
    _make_expert(hidden) do key,shape,limit
        if isnothing(limit)
            return fill(key == "lower.std" ? 0.8f0 : 0.6f0,shape)
        end
        return (2f0 .* rand(rng,Float32,shape) .- 1f0) .* limit
    end
end

function _expert_from_weights(weights)
    _make_expert((512,256,256,128)) do key,shape,_
        a = weights[key]
        size(a) == shape || throw(DimensionMismatch("expected $shape for $key"))
        all(isfinite,a) || throw(ArgumentError("nonfinite $key"))
        return a
    end
end

"""Load the actor and critic pairs of an official PPO-MA teacher."""
load_expert(path::AbstractString) = _expert_from_weights(read_expert_weights(path))

function _expert_net(p,state,scan)
    x = state
    if !isempty(p.cnn)
        # Height scans use y-fastest order, like PyTorch NCHW flattened
        # across a 16 × 10 grid. The last convolution has no activation.
        y = reshape(scan,10,16,1,:)
        for i in 1:2
            c = p.cnn[i]
            y = NNlib.conv(y,c.w; stride=2,pad=1,flipped=true) .+ reshape(c.b,1,1,:,1)
            i == 1 && (y = NNlib.relu.(y))
        end
        x = vcat(reshape(y,128,:),state)
    end
    for i in eachindex(p.mlp)
        layer = p.mlp[i]
        x = layer.w * x .+ layer.b
        i < length(p.mlp) && (x = NNlib.elu.(x))
    end
    return x
end

"""Deterministic 29-joint action mean, with 575 history and 160 scan values per column."""
function expert_action(e::Expert,state::AbstractMatrix,scan::AbstractMatrix)
    n = size(state,2)
    x,h = _check_batch(state,575,n),_check_batch(scan,160,n)
    return vcat(_expert_net(e.lower.actor.net,x,h),_expert_net(e.upper.actor.net,x,h))
end
expert_action(e::Expert,x::AbstractVector,h::AbstractVector) =
    vec(expert_action(e,reshape(x,:,1),reshape(h,:,1)))

"""Gather each column from the indicated expert, using RPL's zero-based terrain IDs."""
function expert_action(experts::Union{Tuple,AbstractVector},state,scan,routes::AbstractVector{<:Integer})
    n = length(routes)
    x,h = _check_batch(state,575,n),_check_batch(scan,160,n)
    all(i -> 0 <= i < length(experts),routes) || throw(ArgumentError("unknown terrain ID"))
    actions = Matrix{Float32}(undef,29,n)
    for (i,e) in enumerate(experts)
        ids = findall(==(i-1),routes)
        isempty(ids) || (actions[:,ids] = expert_action(e,x[:,ids],h[:,ids]))
    end
    return actions
end

"""Insert raw base-frame velocity and hand forces into each of five sorted state frames."""
function expert_critic_state(state,linear,force)
    n = size(state,2)
    x = reshape(_check_batch(state,575,n),115,:)
    v = reshape(_check_batch(linear,15,n),3,:)
    f = reshape(_check_batch(force,30,n),6,:)
    return reshape(vcat(x[1:32,:],2f0 .* v,x[33:98,:],0.1f0 .* f,x[99:end,:]),620,n)
end

"""Lower and upper body values, from five privileged 124-feature observations per column."""
function expert_value(e::Expert,state,scan)
    n = size(state,2)
    x,h = _check_batch(state,620,n),_check_batch(scan,160,n)
    return vcat(_expert_net(e.lower.critic,x,h),_expert_net(e.upper.critic,x,h))
end

function _expert_logprob(actions,mu,sigma)
    z = (actions .- mu) ./ sigma
    return -sum(0.5f0 .* abs2.(z) .+ log.(sigma) .+ Float32(log(2pi)/2); dims=1)
end

"""Draw an unsquashed diagonal Gaussian action. Keep the two old log densities for PPO."""
function sample_expert(rng,e::Expert,state,scan)
    means = expert_action(e,state,scan)
    std = repeat(vcat(e.lower.actor.std,e.upper.actor.std),1,size(means,2))
    actions = means .+ std .* randn(rng,Float32,size(means))
    lp(ids) = _expert_logprob(actions[ids,:],means[ids,:],std[ids,:])
    return (; actions,means,std,logprob=vcat(lp(1:15),lp(16:29)))
end

"""
    expert_gae(rewards, values, dones, bootstrap; gamma=0.99f0, lambda=0.95f0)

Returns and standardized advantages for independently rewarded bodies.
Rewards/values are 2 × environments × steps, dones are environments × steps,
and bootstrap is the last 2 × environments value matrix. For time limits,
include γV(final observation) in the reward and mark the transition done.
"""
function expert_gae(rewards,values,dones,bootstrap; gamma=0.99f0,lambda=0.95f0)
    n,t = size(dones)
    n > 0 && t > 0 && size(rewards) == size(values) == (2,n,t) && size(bootstrap) == (2,n) ||
        throw(DimensionMismatch("invalid PPO-MA trajectory dimensions"))
    0 <= gamma <= 1 && 0 <= lambda <= 1 && all(x -> x in (0,1),dones) &&
        all(a -> all(isfinite,a),(rewards,values,bootstrap)) || throw(ArgumentError("invalid trajectory"))
    carry = zeros(Float32,2,n)
    returns = Array{Float32}(undef,2,n,t)
    for i in t:-1:1
        cont = Float32(gamma) .* (1f0 .- reshape(dones[:,i],1,:))
        future = i == t ? bootstrap : values[:,:,i+1]
        carry .= rewards[:,:,i] .+ cont .* future .- values[:,:,i] .+ cont .* Float32(lambda) .* carry
        returns[:,:,i] .= carry .+ values[:,:,i]
    end
    adv = returns .- Float32.(values)
    dims = (2,3)
    advantages = (adv .- mean(adv; dims)) ./ (std(adv; dims,corrected=n*t>1) .+ 1f-8)
    return (; returns,advantages)
end

# Signed permutations for reflection about the sagittal plane. The command
# tuple is yaw rate, height, vx, vy, stand flag, waist yaw/roll/pitch.
const _LEG_MIRROR = [7,-8,-9,10,11,-12,1,-2,-3,4,5,-6,-13,-14,15]
const _ARM_MIRROR = [8,-9,-10,11,-12,13,-14,1,-2,-3,4,-5,6,-7]
function _expert_state_mirror(privileged)
    shift(idx,n) = idx .+ n .* sign.(idx)
    joints = [_LEG_MIRROR;shift(_ARM_MIRROR,15)]
    v = privileged ? [33,-34,35] : Int[]
    f = privileged ? [105,-106,107,102,-103,104] : Int[]
    offset = length(v)
    commands = [-33,34,35,-36,37,-38,-39,40]
    gravity = shift([99,-100,101],offset+length(f))
    return [joints; -30; 31; -32; v; shift(commands,offset);
            shift(joints,40+offset); shift(joints,69+offset); f;
            gravity; shift(_ARM_MIRROR,last(gravity))]
end
const _ACTOR_MIRROR = _expert_state_mirror(false)
const _CRITIC_MIRROR = _expert_state_mirror(true)
const _SCAN_MIRROR = collect(10:-1:1)

function _expert_reflect(x,indices)
    frames = reshape(x,length(indices),:)
    return reshape(frames[abs.(indices),:] .* Float32.(sign.(indices)),size(x))
end

mutable struct _BodyPPO{A,C}
    actor::A
    critic::C
    rate::Float32
end

"""Independent AdamW state and adaptive KL schedules for the two expert policies."""
struct ExpertPPO{E,L,U,C}
    expert::E
    lower::L
    upper::U
    config::C
end

function ExpertPPO(expert::Expert; symmetry=true,learning_rate=1f-5,clip=0.2f0,
                   desired_kl=0.01f0,entropy_coef=0.01f0,max_grad_norm=1f0)
    lr, bound, kl, ent, grad = Float32.((learning_rate,clip,desired_kl,entropy_coef,max_grad_norm))
    all(isfinite,(lr,bound,kl,ent,grad)) && lr > 0 && 0 < bound < 1 && kl >= 0 && ent >= 0 &&
        grad > 0 && symmetry isa Bool || throw(ArgumentError("invalid expert PPO configuration"))
    adam(x) = Optimisers.setup(Optimisers.AdamW(;eta=lr,lambda=0.01f0),x)
    body(p) = _BodyPPO(adam(p.actor),adam(p.critic),lr)
    cfg = (; symmetry,bound,kl,ent,grad,min_lr=min(lr,1f-5),max_lr=max(lr,1f-2))
    return ExpertPPO(expert,body(expert.lower),body(expert.upper),cfg)
end

function _expert_minibatch(batch,ids,part,mirror)
    joints,signs = part == 1 ? (1:15,_LEG_MIRROR) : (16:29,_ARM_MIRROR)
    augment(x,idx) = mirror ? hcat(x,_expert_reflect(x,idx)) : x
    function scalar(x)
        row = x[part:part,ids]
        return mirror ? hcat(row,row) : row
    end
    return (state=augment(batch.state[:,ids],_ACTOR_MIRROR),
            scan=augment(batch.scan[:,ids],_SCAN_MIRROR),
            actions=augment(batch.actions[joints,ids],signs),
            critic_state=augment(batch.critic_state[:,ids],_CRITIC_MIRROR),
            critic_scan=augment(batch.critic_scan[:,ids],_SCAN_MIRROR),
            values=scalar(batch.values),returns=scalar(batch.returns),
            advantages=scalar(batch.advantages),logprob=scalar(batch.logprob),
            means=batch.means[joints,ids],std=batch.std[joints,ids],signs)
end

function _expert_actor_loss(actor,b,cfg)
    mu = _expert_net(actor.net,b.state,b.scan)
    logratio = _expert_logprob(b.actions,mu,actor.std) .- b.logprob
    ratio = exp.(clamp.(logratio,-20f0,20f0))
    clipped = clamp.(ratio,1f0-cfg.bound,1f0+cfg.bound)
    surrogate = mean(max.(.-ratio .* b.advantages, .-clipped .* b.advantages))
    entropy = sum(log.(actor.std) .+ Float32(log(2pi*exp(1))/2))
    n = size(b.means,2)
    current = mu[:,1:n]
    sym = cfg.symmetry ? mean(abs2,mu[:,n+1:end] .- _expert_reflect(current,b.signs)) : 0f0
    return surrogate - cfg.ent * entropy + sym, (; entropy,sym,current)
end

function _expert_value_loss(critic,b,cfg)
    value = _expert_net(critic,b.critic_state,b.critic_scan)
    clipped = b.values .+ clamp.(value .- b.values,-cfg.bound,cfg.bound)
    return mean(max.(abs2.(value .- b.returns),abs2.(clipped .- b.returns)))
end

_expert_energy(x::AbstractArray) = sum(abs2,x)
_expert_energy(x::Union{Tuple,NamedTuple}) = sum(_expert_energy,values(x);init=0f0)
_expert_energy(::Nothing) = 0f0
_expert_scale!(x::AbstractArray,k) = (x .*= k)
_expert_scale!(x::Union{Tuple,NamedTuple},k) = foreach(a -> _expert_scale!(a,k),values(x))
_expert_scale!(::Nothing,k) = nothing

function _expert_step!(p,opt,b,cfg)
    actor = Zygote.withgradient(a -> _expert_actor_loss(a,b,cfg),p.actor)
    critic = Zygote.withgradient(c -> _expert_value_loss(c,b,cfg),p.critic)
    loss, stats = actor.val
    # KL(old || current), without the extra mirrored samples.
    sigma = p.actor.std
    kl = mean(sum(log.(sigma ./ b.std) .+
              (abs2.(b.std) .+ abs2.(stats.current .- b.means)) ./ (2f0 .* abs2.(sigma)) .- 0.5f0; dims=1))
    ga,gc = only(actor.grad),only(critic.grad)
    na,nc = sqrt(_expert_energy(ga)),sqrt(_expert_energy(gc))
    all(isfinite,(loss,critic.val,kl,na,nc)) || throw(DomainError(loss,"nonfinite PPO update"))
    if cfg.kl > 0
        kl > 2cfg.kl && (opt.rate = max(cfg.min_lr,opt.rate/1.5f0))
        0 < kl < cfg.kl/2 && (opt.rate = min(cfg.max_lr,opt.rate*1.5f0))
        Optimisers.adjust!(opt.actor,opt.rate)
        Optimisers.adjust!(opt.critic,opt.rate)
    end
    na > cfg.grad && _expert_scale!(ga,cfg.grad / na)
    nc > cfg.grad && _expert_scale!(gc,cfg.grad / nc)
    Optimisers.update!(opt.actor,p.actor,ga)
    Optimisers.update!(opt.critic,p.critic,gc)
    p.actor.std .= max.(p.actor.std,1f-6)
    return (; actor_loss=loss,critic_loss=critic.val,entropy=stats.entropy,kl,
            symmetry_loss=stats.sym,actor_grad_norm=na,critic_grad_norm=nc,learning_rate=opt.rate)
end

"""
    expert_update!(trainer, batch; epochs=5, minibatches=4, rng=Random.default_rng())

Optimize the lower and upper actors and critics. Flatten the environment and
step axes of `expert_gae` outputs to columns. Supply `state`, `scan`,
`critic_state`, `critic_scan`, the four arrays from `sample_expert`, and
`values`, `returns`, `advantages`. Advantage standardization is per rollout.
The returned update count is per body. Norms are measured before clipping.
"""
function expert_update!(trainer::ExpertPPO,batch; epochs=5,minibatches=4,rng=Random.default_rng())
    n = size(batch.state,2)
    epochs isa Int && epochs > 0 && minibatches isa Int && 1 <= minibatches <= n ||
        throw(ArgumentError("invalid number of epochs or minibatches"))
    for (name,rows) in pairs((state=575,scan=160,critic_state=620,critic_scan=160,actions=29,
                              means=29,std=29,logprob=2,values=2,returns=2,advantages=2))
        x = getproperty(batch,name)
        eltype(x) == Float32 || throw(ArgumentError("expected Float32 $name"))
        _check_batch(x,rows,n)
    end
    all(>(0),batch.std) || throw(ArgumentError("invalid previous action standard deviations"))
    function train_body(p,opt,part)
        metrics = NamedTuple[]
        for _ in 1:epochs
            order = randperm(rng,n)
            for j in 1:minibatches
                ids = order[(j-1)*n ÷ minibatches+1:j*n ÷ minibatches]
                b = _expert_minibatch(batch,ids,part,trainer.config.symmetry)
                push!(metrics,_expert_step!(p,opt,b,trainer.config))
            end
        end
        avg = map(k -> mean(getproperty(m,k) for m in metrics),keys(first(metrics)))
        return (; NamedTuple{keys(first(metrics))}(avg)..., learning_rate=opt.rate)
    end
    return (updates=epochs*minibatches, lower=train_body(trainer.expert.lower,trainer.lower,1),
            upper=train_body(trainer.expert.upper,trainer.upper,2))
end
