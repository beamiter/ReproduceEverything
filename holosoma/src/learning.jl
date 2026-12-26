# CPU fine-tuning. All tensors use samples in columns. The policy arrays belong
# to a private copy, so a training update never mutates a loaded release.
struct Net
    layers::NTuple{4,Dense}
    norms::Vector{Tuple{Vector{Float32},Vector{Float32}}}
end
Net(p::Policy) = Net(p.layers,p.norms)
function _critic(rng,n,sac)
    dims = (n,128,64,32,sac ? 101 : 1)
    layers = ntuple(4) do i
        m,k = dims[i+1],dims[i]
        Dense(randn(rng,Float32,m,k) .* sqrt(2f0/k),zeros(Float32,m))
    end
    norms = [(ones(Float32,k),zeros(Float32,k)) for k in (sac ? (128,64,32) : ())]
    Net(layers,norms)
end
function _arrays(net)
    a = AbstractArray{Float32}[]
    for layer in net.layers
        push!(a,layer.w,layer.b)
    end
    for (γ,β) in net.norms
        push!(a,γ,β)
    end
    a
end

# Retain the preactivations needed for the ELU or LayerNorm-SiLU adjoint.
function _forward(net,x)
    inputs = Matrix{Float32}[x]
    for i in 1:3
        z = net.layers[i](inputs[end])
        if isempty(net.norms)
            push!(inputs,_elu.(z))
        else
            γ,β = net.norms[i]
            push!(inputs,_silu.(_normalize(z) .* γ .+ β))
        end
    end
    net.layers[4](inputs[end]),inputs
end

function _backward(net,inputs,δ)
    grads = Vector{AbstractArray{Float32}}(undef,8+2length(net.norms))
    for i in 4:-1:1
        layer,x = net.layers[i],inputs[i]
        if i < 4
            if isempty(net.norms)
                δ = δ .* min.(1f0,inputs[i+1] .+ 1f0)
            else
                γ,β = net.norms[i]
                z = layer(x)
                z .-= mean(z;dims=1)
                invstd = 1f0 ./ sqrt.(mean(abs2,z;dims=1) .+ 1f-5)
                normed = z .* invstd
                y = normed .* γ .+ β
                σ = 1f0 ./ (1f0 .+ exp.(-y))
                dy = δ .* σ .* (1f0 .+ y .* (1f0 .- σ))
                grads[7+2i] = vec(sum(dy .* normed;dims=2))
                grads[8+2i] = vec(sum(dy;dims=2))
                g = dy .* γ
                δ = (g .- mean(g;dims=1) .- normed .* mean(g .* normed;dims=1)) .* invstd
            end
        end
        grads[2i-1] = δ*x'
        grads[2i] = vec(sum(δ;dims=2))
        δ = layer.w' * δ
    end
    grads,δ
end

mutable struct Adam
    m::Vector{AbstractArray{Float32}}
    v::Vector{AbstractArray{Float32}}
    t::Int
end
Adam(params) = Adam(zero.(params),zero.(params),0)
function _update!(params,adam,grads,lr)
    length(params) == length(grads) == length(adam.m) || error("optimizer layout")
    gnorm = sqrt(sum(g -> sum(abs2,g),grads))
    isfinite(gnorm) || error("nonfinite gradient")
    s = inv(max(1f0,gnorm))
    adam.t += 1
    η = lr*sqrt(1f0-.999f0^adam.t)/(1f0-.9f0^adam.t)
    for (w,g,m,v) in zip(params,grads,adam.m,adam.v)
        @. m = .9f0*m + .1f0*s*g
        @. v = .999f0*v + .001f0*(s*g)^2
        @. w -= η*m/(sqrt(v)+1f-8)
    end
end

struct Transition
    obs::Vector{Float32}
    action::Vector{Float32}
    reward::Float32
    next::Vector{Float32}
    terminal::Bool
    boundary::Bool
end
mutable struct Trainer
    policy::Policy
    rng::Xoshiro
    actor_opt::Adam
    critics::Vector{Net}
    targets::Vector{Net}
    critic_opts::Vector{Adam}
    logstd::Vector{Float32}
    logalpha::Vector{Float32}
    alpha_opt::Adam
    replay::Vector{Transition}
    rounds::Int
    random_start::Bool
end

"""Initialize CPU PPO or distributional FastSAC from a release. Critics start from scratch."""
function Trainer(policy::Policy;seed=1,random_start=false)
    p = deepcopy(policy)
    rng = Xoshiro(seed)
    if random_start
        # Keep the morphology, action ranges and reference motion. Discard
        # learned normalization, all affine parameters and the actor weights.
        fill!(p.center,0)
        fill!(p.divisor,1)
        for (i,d) in enumerate(p.layers)
            randn!(rng,d.w)
            d.w .*= (i == 4 ? .01f0 : sqrt(2f0))/sqrt(Float32(size(d.w,2)))
            fill!(d.b,0)
        end
        for (γ,β) in p.norms
            fill!(γ,1)
            fill!(β,0)
        end
    end
    n = length(p.center) + (p.sac ? 29 : 0)
    critics = [_critic(rng,n,p.sac) for _ in 1:(p.sac ? 2 : 1)]
    logstd = fill(p.sac ? -4.5f0 : -2.8f0,29)
    random_start && fill!(logstd,p.sac ? -3f0 : -1.2f0)
    logalpha = Float32[log(.002f0)]
    Trainer(p,rng,Adam(push!(_arrays(Net(p)),logstd)),critics,deepcopy(critics),
            [Adam(_arrays(c)) for c in critics],logstd,logalpha,Adam([logalpha]),Transition[],0,random_start)
end

_input(p,x) = (x .- p.center) ./ p.divisor
function _actor!(tr,cache,δ,ds)
    net = Net(tr.policy)
    grads,_ = _backward(net,cache,δ)
    _update!(push!(_arrays(net),tr.logstd),tr.actor_opt,push!(grads,ds),2f-6)
    clamp!(tr.logstd,-5f0,0f0)
end

# Truncations bootstrap from the terminal observation, never from a reset state.
function _gae(r,v,vnext,terminal,boundary;γ=.99f0,λ=.95f0)
    acc = 0f0
    a = similar(r)
    for i in reverse(eachindex(r))
        δ = r[i] + γ*(!terminal[i])*vnext[i] - v[i]
        a[i] = acc = δ + γ*λ*!(terminal[i] || boundary[i])*acc
    end
    a
end

function _batch(rows)
    (x=reduce(hcat,[t.obs for t in rows]),a=reduce(hcat,[t.action for t in rows]),
     r=Float32[t.reward for t in rows],next=reduce(hcat,[t.next for t in rows]),
     terminal=[t.terminal for t in rows],boundary=[t.boundary for t in rows])
end
_gaussian(z,ls) = vec(sum(-.5f0 .* z.^2 .- ls .- .5f0*log(2f0*Float32(π));dims=1))

function _ppo!(tr,rows)
    data = _batch(rows)
    n,p = length(rows),tr.policy
    x = _input(p,data.x)
    critic = only(tr.critics)
    v = vec(first(_forward(critic,x)))
    vn = vec(first(_forward(critic,_input(p,data.next))))
    adv = _gae(data.r,v,vn,data.terminal,data.boundary)
    target = adv .+ v
    adv = (adv .- mean(adv)) ./ (std(adv;corrected=false)+1f-8)
    old = _gaussian((data.a .- predict(p,data.x)) ./ exp.(tr.logstd),tr.logstd)
    stats = nothing
    for _ in 1:4
        μ,cache = _forward(Net(p),x)
        σ = exp.(tr.logstd)
        z = (data.a .- μ) ./ σ
        ratio = exp.(_gaussian(z,tr.logstd) .- old)
        clipped = clamp.(ratio,.8f0,1.2f0)
        surrogate = min.(ratio .* adv,clipped .* adv)
        active = (ratio .* adv .<= clipped .* adv)
        dlog = reshape((-1f0/n) .* active .* ratio .* adv,1,:)
        ds = vec(sum(dlog .* (z.^2 .- 1f0);dims=2))
        _actor!(tr,cache,dlog .* z ./ σ,ds)
        value,vcache = _forward(critic,x)
        err = value .- reshape(target,1,:)
        grads,_ = _backward(critic,vcache,err ./ n)
        _update!(_arrays(critic),only(tr.critic_opts),grads,3f-4)
        stats = (actor_loss=-mean(surrogate),value_loss=mean(abs2,err)/2,clipped=mean(.!active))
    end
    stats
end

const SUPPORT = collect(range(-20f0,20f0,length=101))
function _softmax(logits)
    v = exp.(logits .- maximum(logits;dims=1))
    v ./ sum(v;dims=1)
end
function _project(prob,reward,discount)
    out = zero(prob)
    for j in axes(prob,2), k in eachindex(SUPPORT)
        y = reward[j] + discount[j]*SUPPORT[k]
        u = clamp((y+20f0)*2.5f0,0f0,100f0)
        i = min(99,floor(Int,u))
        w = u-i
        out[i+1,j] += (1-w)*prob[k,j]
        out[i+2,j] += w*prob[k,j]
    end
    out
end

function _sample(tr,x)
    p = tr.policy
    μ,cache = _forward(Net(p),x)
    noise = randn(tr.rng,Float32,size(μ))
    offset = exp.(tr.logstd) .* noise
    u = tanh.(μ .+ offset)
    a = u .* p.scale .+ p.bias
    correction = log.(1f0 .- u.^2 .+ 1f-6) .+ log.(p.scale .+ 1f-6)
    lp = _gaussian(noise,tr.logstd) .- vec(sum(correction;dims=1))
    (;a,lp,cache,u,offset)
end

function _sac!(tr)
    # Each target critic projects its own categorical Bellman distribution.
    # Policy improvement uses the mean expected return across critics.
    n,p = 64,tr.policy
    stats = nothing
    for step in 1:8
        batch = _batch(rand(tr.rng,tr.replay,n))
        x,xn = _input(p,batch.x),_input(p,batch.next)
        next = _sample(tr,xn)
        α = exp(only(tr.logalpha))
        disc = .99f0 .* .!batch.terminal
        r = batch.r .- disc .* α .* next.lp
        loss = 0f0
        for (q,target,opt) in zip(tr.critics,tr.targets,tr.critic_opts)
            probs = _softmax(first(_forward(target,[xn;next.a])))
            dist = _project(probs,r,disc)
            logits,cache = _forward(q,[x;batch.a])
            prob = _softmax(logits)
            loss -= sum(dist .* log.(max.(prob,1f-30)))/n
            grads,_ = _backward(q,cache,(prob-dist) ./ n)
            _update!(_arrays(q),opt,grads,3f-4)
            for (a,b) in zip(_arrays(q),_arrays(target))
                @. b += .005f0*(a-b)
            end
        end
        _update!([tr.logalpha],tr.alpha_opt,[Float32[-α*mean(next.lp)]],3f-4)
        step % 4 == 0 || continue
        actor = _sample(tr,x)
        da = zero(actor.a)
        qmean = 0f0
        for q in tr.critics
            logits,cache = _forward(q,[x;actor.a])
            prob = _softmax(logits)
            value = sum(SUPPORT .* prob;dims=1)
            qmean += mean(value)/2
            dlogits = -prob .* (SUPPORT .- value) ./ (2n)
            _,grad = _backward(q,cache,dlogits)
            da .+= grad[end-28:end,:]
        end
        jac = 1f0 .- actor.u.^2
        dμ = da .* p.scale .* jac .+ (2α/n) .* actor.u .* jac ./ (jac .+ 1f-6)
        ds = vec(sum(dμ .* actor.offset;dims=2)) .- α
        _actor!(tr,actor.cache,dμ,ds)
        stats = (actor_loss=α*mean(actor.lp)-qmean,value_loss=loss,alpha=α)
    end
    stats
end

function _score(c,x,cmd,raw,old)
    if tracking(c.policy)
        k = _frame(c)
        Δ = x[8:36] - c.policy.clip[1:29,k]
        R = _torso(x)' * _rz(c.yaw_delta) * _ref_rot(c.policy,k)
        tracking_reward = exp(-mean(abs2,Δ)/.04) + exp(-(3-tr(R))/.09)
    else
        v = _rz(_yaw(_rotation(x[4:7])))' * x[37:39]
        tracking_reward = exp(-((v[1]-cmd[1])^2+(v[2]-cmd[2])^2)/.25) +
                          exp(-(x[42]-cmd[3])^2/.25)
    end
    Float32(.05*(tracking_reward - .02mean(abs2,raw-old)) - _fell(x))
end

"""Collect a segment and update actor and critics. With start_frame, advance through
the reference even after a fall and reset to standing at the end of the clip."""
function train_round!(tr::Trainer,s::Simulator;steps=128,command=nothing,start_frame=nothing)
    steps >= 2 || throw(ArgumentError("collect at least two steps"))
    p = tr.policy
    p.name == s.policy.name || throw(ArgumentError("simulator and actor must use the same release"))
    sweep = !isnothing(start_frame)
    sweep && !tracking(p) && throw(ArgumentError("a sweep requires a motion"))
    p.clip == s.policy.clip || throw(ArgumentError("simulator and actor use different motions"))
    frames = size(p.clip,2)
    start_frame = something(start_frame,0)
    c,x = Controller(p;start_frame),reset!(s)
    cmd = isnothing(command) ? (tracking(p) ? ZERO_CMD : (.2+.5rand(tr.rng),.2rand(tr.rng)-.1,0.)) : command
    rows = Transition[]
    for i in 1:steps
        obs = observe(c,x,cmd)
        if p.sac
            a = vec(_sample(tr,reshape(_input(p,obs),:,1)).a)
        else
            a = predict(p,obs) .+ exp.(tr.logstd) .* randn(tr.rng,Float32,29)
        end
        old = copy(c.last)
        out = _apply!(c,x,cmd,a)
        x = advance!(s,out.target)
        done = _fell(x)
        reward = _score(c,x,cmd,out.action,old)
        # A wrap is a time-limit boundary. Keep the physical terminal observation
        # for bootstrap and never carry the previous action across resets.
        wrap = sweep && c.start_frame+c.tick == frames
        push!(rows,Transition(obs,a,reward,observe(c,x,cmd),done,done || wrap || i == steps))
        if done || wrap
            reset!(c;start_frame=sweep ? mod(start_frame+i,frames) : 0)
            x = reset!(s)
        end
    end
    if p.sac
        append!(tr.replay,rows)
        length(tr.replay) > 8192 && deleteat!(tr.replay,1:length(tr.replay)-8192)
        update = _sac!(tr)
    else
        update = _ppo!(tr,rows)
    end
    tr.rounds += 1
    stats = (;round=tr.rounds,steps,command=cmd,falls=count(r->r.terminal,rows),
             reward=mean(r->r.reward,rows),update...)
    sweep ? (;stats...,start_frame,last_frame=mod(start_frame+steps-1,frames)) : stats
end
