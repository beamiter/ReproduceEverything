export WorldModel, world_input, world_target, integrate_world, predict, fit_world, screen_world!

# The nominal context is foot friction 1, no encoder offset, no perturbation to the pelvis.
const NOMINAL_CONTEXT = [1.; zeros(32)]

function world_input(s,a,context=NOMINAL_CONTEXT)
    length(a)==29 && length(context)==33 || throw(DimensionMismatch("expected 29 actions and 33 context values"))
    H = _heading(s.R)
    [s.p[3]; collect(_actor_rot6(H'*s.R)); s.R'*s.v; s.R'*s.w; s.q; s.qd;
     a; (context[1]-.75)/.45; context[2:30]/.01; context[31:33]/.05]
end

"""Regression target after subtracting the velocity drift, in heading and link coordinates."""
function world_target(s,t; implicit=.625)
    H = _heading(s.R)
    R = s.R'
    u = DT*(1-implicit)
    b = DT*implicit
    [H'*(t.p-s.p-u*s.v-b*t.v); _so3log(R*t.R)-R*(u*s.w+b*t.w);
     R*(t.v-s.v); R*(t.w-s.w); t.q-s.q-u*s.qd-b*t.qd; t.qd-s.qd]
end

"""Integrate the network's 70 local corrections to a new floating-base G1 state."""
function integrate_world(s,d; implicit=.625)
    length(d)==70 || throw(DimensionMismatch("expected 70 dynamics outputs"))
    all(isfinite,d) || throw(ArgumentError("nonfinite world prediction"))
    u = DT*(1-implicit)
    b = DT*implicit
    v = s.v + s.R*d[7:9]
    w = s.w + s.R*d[10:12]
    qd = s.qd + d[42:70]
    p = s.p + _heading(s.R)*d[1:3] + u*s.v + b*v
    R = s.R*_so3exp(d[4:6]+s.R'*(u*s.w+b*w))
    q = s.q + d[13:41] + u*s.qd + b*qd
    (;p,R,v,w,q,qd)
end

# Compact CPU variant of the SiLU / LayerNorm transition MLP. Normalizers
# are fit only on the supplied real transitions, never on the evaluation set.
struct WorldModel
    weights::Vector{Matrix{Float32}}
    biases::Vector{Vector{Float32}}
    gains::Vector{Vector{Float32}}
    shifts::Vector{Vector{Float32}}
    xmean::Vector{Float32}
    xstd::Vector{Float32}
    ymean::Vector{Float32}
    ystd::Vector{Float32}
    implicit::Float64
end
function WorldModel(rng,X,Y;hidden=(128,128),implicit=.625)
    size(X,1)==133 && size(Y)==(70,size(X,2)) && size(X,2)>0 ||
        throw(DimensionMismatch("expected 133xN inputs and 70xN targets"))
    all(isfinite,X) && all(isfinite,Y) || throw(ArgumentError("nonfinite training pair"))
    !isempty(hidden) && all(>(1),hidden) && implicit > 0 || throw(ArgumentError("invalid network"))
    dims = [133;collect(hidden);70]
    W = [randn(rng,Float32,o,i)/sqrt(Float32(i)) for (i,o) in zip(dims,dims[2:end])]
    fill!(last(W),0f0)
    stats(A,eps) = (vec(mean(A;dims=2)),vec(sqrt.(var(A;dims=2,corrected=false).+eps^2)))
    WorldModel(W,[zeros(Float32,i) for i in dims[2:end]],[ones(Float32,i) for i in hidden],
               [zeros(Float32,i) for i in hidden],stats(X,1f-2)...,stats(Y,1f-4)...,implicit)
end

function _world_forward(m,x,tape=nothing)
    for i in eachindex(m.gains)
        h = m.weights[i]*x .+ m.biases[i]
        h .-= mean(h;dims=1)
        invstd = inv.(sqrt.(mean(abs2,h;dims=1) .+ 1f-5))
        z = h .* invstd
        u = z .* m.gains[i] .+ m.shifts[i]
        σ = @. inv(1f0+exp(-u))
        isnothing(tape) || push!(tape,(;x,z,u,σ,invstd))
        x = u .* σ
    end
    last(m.weights)*x .+ last(m.biases),x
end

function predict(m::WorldModel,s,a,context=NOMINAL_CONTEXT)
    x = Float32.(world_input(s,a,context))
    y,_ = _world_forward(m,reshape((x-m.xmean)./m.xstd,:,1))
    integrate_world(s,vec(y).*m.ystd.+m.ymean;implicit=m.implicit)
end

_world_params(m) = [m.weights; m.biases; m.gains; m.shifts]
function _world_loss_grad(m,x,y)
    tape = NamedTuple[]
    pred,lastx = _world_forward(m,x,tape)
    δ = pred-y
    loss = mean(abs2,δ)
    δ .*= 2f0/length(δ)
    W,b,g,h = map(v->similar(v),(m.weights,m.biases,m.gains,m.shifts))
    W[end] = δ*lastx'
    b[end] = vec(sum(δ;dims=2))
    for i in reverse(eachindex(tape))
        t = tape[i]
        du = m.weights[i+1]'*δ
        @. du *= t.σ*(1+t.u*(1-t.σ))
        g[i] = vec(sum(du.*t.z;dims=2))
        h[i] = vec(sum(du;dims=2))
        dz = du .* m.gains[i]
        δ = t.invstd .* (dz .- mean(dz;dims=1) .- t.z .* mean(t.z.*dz;dims=1))
        W[i] = δ*t.x'
        b[i] = vec(sum(δ;dims=2))
    end
    loss,[W;b;g;h]
end

"""Train a one-step residual model from Julia simulator runs with clipped Adam gradients."""
function fit_world(runs; hidden=(128,128), implicit=.625, steps=200, batch=128,
                   lr=2e-3, rng=Xoshiro(0))
    steps >= 1 && batch >= 1 && isfinite(lr) && lr>0 || throw(ArgumentError("invalid optimizer"))
    pairs = [(r.states[i],a,r.states[i+1]) for r in runs for (i,a) in enumerate(r.actions)]
    isempty(pairs) && throw(ArgumentError("no transitions"))
    X = stack(t->Float32.(world_input(t[1],t[2])),pairs)
    Y = stack(t->Float32.(world_target(t[1],t[3];implicit)),pairs)
    m = WorldModel(rng,X,Y;hidden,implicit)
    X = (X .- m.xmean)./m.xstd
    Y = (Y .- m.ymean)./m.ystd
    loss() = mean(abs2,first(_world_forward(m,X))-Y)
    before = loss()
    params = _world_params(m)
    avg,sq = zero.(params),zero.(params)
    for t in 1:steps
        cols = rand(rng,axes(X,2),batch)
        _,grad = _world_loss_grad(m,X[:,cols],Y[:,cols])
        scale = inv(max(1f0,sqrt(sum(g->sum(abs2,g),grad))))
        α = Float32(lr*sqrt(1-.999^t)/(1-.9^t))
        for (p,g,a,b) in zip(params,grad,avg,sq)
            @. a = .9f0*a + .1f0*(scale*g)
            @. b = .999f0*b + .001f0*(scale*g)^2
            @. p -= α*a/(sqrt(b)+1f-8)
        end
    end
    after = loss()
    isfinite(after) || error("world training diverged")
    m,(;transitions=length(pairs),hidden,steps,batch,before,after)
end

"""Freeze the actor, run complete imagined clips and update the segment review queue."""
function screen_world!(c::Curriculum,m,actor,clips;kwargs...)
    length.(clips) == c.lengths || throw(DimensionMismatch("clip lengths changed"))
    screen_clips!(c;kwargs...) do i,lo,hi
        clip = clips[i]
        x = _initial(clip[lo],nothing)
        history,prev = ActorHistory(),zeros(Float32,29)
        margins,errors = Float64[],Float64[]
        for f in lo:hi-1
            push!(history,actor_observation(x,prev,clip[f].R))
            a = actor_action(actor,history,actor_goal(clip,f))
            x = predict(m,x,a)
            z = tracking_reward(x,clip[f+1],a,prev)
            push!(margins,z.margin)
            push!(errors,z.body_rmse)
            z.failed && break
            prev = a
        end
        margins,errors
    end
end

export load_world

"""Read the compact PyTorch model exported by scripts/finetune.py --world."""
function load_world(path)
    data = npzread(path)
    function tensor(key,dims)
        t = data[key]
        eltype(t)==Float32 && size(t)==dims && all(isfinite,t) || error("invalid tensor $key")
        t
    end
    function stats(prefix,n,eps)
        μ = tensor(prefix*".mean",(n,))
        v = tensor(prefix*".var",(n,))
        all(>=(0),v) || error("negative variance")
        μ,sqrt.(v .+ eps^2)
    end
    hidden = get(data,"hidden",[128,128])
    implicit = only(get(data,"implicit",[.625]))
    !isempty(hidden) && all(>(1),hidden) && isfinite(implicit) && implicit>0 || error("invalid model")
    dims = [133;hidden;70]
    n = length(hidden)
    W = [tensor("net.$(3i-3).weight",(dims[i+1],dims[i])) for i in 1:n+1]
    b = [tensor("net.$(3i-3).bias",(dims[i+1],)) for i in 1:n+1]
    g = [tensor("net.$(3i-2).weight",(hidden[i],)) for i in 1:n]
    h = [tensor("net.$(3i-2).bias",(hidden[i],)) for i in 1:n]
    WorldModel(W,b,g,h,stats("in_norm",133,1f-2)...,stats("out_norm",70,1f-4)...,implicit)
end

export save_world

"""Write Julia weights in the same linear/LayerNorm layout as the eager PyTorch trainer."""
function save_world(path,m::WorldModel)
    data = Dict{String,Any}("in_norm.mean"=>m.xmean,"out_norm.mean"=>m.ymean,
        "in_norm.var"=>max.(m.xstd.^2 .- 1f-4,0f0),"out_norm.var"=>max.(m.ystd.^2 .- 1f-8,0f0),
        "implicit"=>[m.implicit],"hidden"=>length.(m.gains))
    for i in eachindex(m.weights)
        data["net.$(3i-3).weight"] = m.weights[i]
        data["net.$(3i-3).bias"] = m.biases[i]
    end
    for i in eachindex(m.gains)
        data["net.$(3i-2).weight"] = m.gains[i]
        data["net.$(3i-2).bias"] = m.shifts[i]
    end
    npzwrite(path,data)
end
