"""Four experts in the order of RPL's terrain_idx_obs values 0 through 3."""
function load_teachers(root)
    paths = checkpoint_paths(root).teachers
    for i in eachindex(paths)
        bytes2hex(open(SHA.sha256,paths[i])) == _EXPERT_RELEASES[i] ||
            throw(ArgumentError("wrong checkpoint for $(TERRAINS[i])"))
    end
    return map(load_expert,paths)
end

"""Mutable Adam state for full-network dual-camera DAgger training."""
mutable struct DAgger{M,O}
    student::M
    optimizer::O
    iteration::Int
    rate::Float32
    warmup::Int
    period::Int
    function DAgger(s::Student; learning_rate=1f-3, warmup=100, period=10000)
        0 < learning_rate < Inf && 0 <= warmup < period || throw(ArgumentError("invalid learning schedule"))
        optimizer = Optimisers.setup(Optimisers.Adam(Float32(learning_rate)),s.params)
        new{typeof(s),typeof(optimizer)}(s, optimizer, 0, learning_rate, warmup, period)
    end
end

function dagger_rate(d::DAgger)
    i = d.iteration
    if i < d.warmup
        return d.rate * (0.001f0 + 0.999f0*i/d.warmup)
    end
    phase = min((i-d.warmup)/d.period,1)
    floor_rate = min(1f-6,d.rate)
    return Float32(floor_rate + (d.rate-floor_rate)*(1+cospi(phase))/2)
end

function _imitation(prediction,targets)
    err = prediction .- targets
    lower = mean(abs2,err[1:15,:])
    upper = mean(abs2,err[16:29,:])
    return lower+upper
end

_student_energy(g::AbstractArray) = sum(abs2,g)
_student_energy(g::Union{NamedTuple,Tuple}) = sum(_student_energy,g; init=0f0)
_student_energy(::Nothing) = 0f0
_student_scale!(g::AbstractArray,c) = (g .*= c)
_student_scale!(g::Union{NamedTuple,Tuple},c) = foreach(a -> _student_scale!(a,c),g)
_student_scale!(::Nothing,c) = nothing

function _dagger_step!(d,x,z,v,y)
    val,grads = Zygote.withgradient(d.student.params) do p
        _imitation(_student_forward(p,d.student.threshold,x,z,v,x),y)
    end
    g = only(grads)
    # The original has a separate gradient norm budget for each actor.
    low = Base.structdiff(g,(upper=nothing,))
    nl = sqrt(_student_energy(low))
    nu = sqrt(_student_energy(g.upper))
    all(isfinite,(val,nl,nu)) || throw(DomainError(val,"nonfinite DAgger update"))
    nl > 1 && _student_scale!(low,inv(nl))
    nu > 1 && _student_scale!(g.upper,inv(nu))
    Optimisers.update!(d.optimizer,d.student.params,g)
    return (;loss=val,lower_grad_norm=nl,upper_grad_norm=nu)
end

"""
    distill!(trainer, state, depth, velocity, labels; epochs=5, minibatches=4, rng)

One DAgger iteration on student-visited states. Labels are the noiseless
means returned by the routed teachers. All samples are used every epoch.
"""
function distill!(d::DAgger,state,depth,velocity,labels; epochs::Int=5,minibatches::Int=4,
                  rng=Random.default_rng())
    b = size(state,2)
    1 <= minibatches <= b && epochs > 0 || throw(ArgumentError("invalid DAgger batch schedule"))
    x,z,v,y = (_check_batch(state,575,b),_check_batch(depth,5184,b),
               _check_batch(velocity,2,b),_check_batch(labels,29,b))
    rate = dagger_rate(d)
    Optimisers.adjust!(d.optimizer,rate)
    loss = nl = nu = 0.0
    for _ in 1:epochs
        order = randperm(rng,b)
        for j in 1:minibatches
            ids = order[(j-1)*b÷minibatches+1:j*b÷minibatches]
            step = _dagger_step!(d,x[:,ids],z[:,ids],v[:,ids],y[:,ids])
            loss += step.loss * length(ids)
            nl += step.lower_grad_norm
            nu += step.upper_grad_norm
        end
    end
    d.iteration += 1
    updates = epochs*minibatches
    return (;iteration=d.iteration,updates,rate,loss=loss/(epochs*b),
            lower_grad_norm=nl/updates,upper_grad_norm=nu/updates)
end
