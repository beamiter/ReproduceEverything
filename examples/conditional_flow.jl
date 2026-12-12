# See CONDITIONAL_FLOW_STUDY.md for the paired experiment and its scope.
module ConditionalFlowStudy
using Random, LinearAlgebra, Statistics
include(joinpath(@__DIR__,"..","diffusion","diffusion_final.jl"))
using .JuliaFunDiffusion

const SEEDS = (44101,44102,44103)
const UPDATES = 6000
const BATCH = 256
const METHODS = (:uniform,:logit_normal)
const CONDITIONS = [(a,b) for a in (-.95,-.35,.35,.95) for b in (-.8,0.,.8)]
const OFFSET = 1.6
const WIDTH = .3

# Integral of the standard normal density via the power series for
# (Phi(x)-1/2)/phi(x). On the positive half-axis all terms have one sign.
function normal_cdf(x)
    z = abs(x)
    z >= 8.5 && return x < 0 ? 0. : 1.
    term = total = z
    for j in 1:200
        term *= z*z/(2j+1)
        total += term
        term <= eps(total) && break
    end
    return clamp(.5+copysign(total*exp(-z^2/2)/sqrt(2π),x),0.,1.)
end

function quantile_of(cdf,prob)
    lo, hi = -10., 10.
    for _ in 1:60
        mid = (lo+hi)/2
        if cdf(mid) < prob
            lo = mid
        else
            hi = mid
        end
    end
    return (lo+hi)/2
end

function mixture_cdf(y,a,b)
    p, center = .5+.3a, .75b
    return (1-p)*normal_cdf((y-center+OFFSET)/WIDTH) + p*normal_cdf((y-center-OFFSET)/WIDTH)
end

function evaluation(conditions,count)
    p = ((1:count) .- .5)./count
    z = [quantile_of(normal_cdf,r) for r in p]
    target = [quantile_of(y->mixture_cdf(y,a,b),r) for r in p, (a,b) in conditions]
    a = repeat(first.(conditions);inner=count)
    b = repeat(last.(conditions);inner=count)
    initial = reshape(repeat(z,length(conditions)),1,:)
    return (;conditions,count,target,initial,a=reshape(a,1,:),b=reshape(b,1,:))
end

# Given a mixture component, X(t) is Gaussian with known conditional
# E[Y-Z | X(t)]. Bayes' rule supplies the posterior mixing weight.
function exact_velocity(x,t,a,b)
    var = (1 .- t).^2 .+ (WIDTH.*t).^2
    p = .5 .+ .3 .* a
    center = .75 .* b
    odds = log.(p ./ (1 .- p)) .+ 2OFFSET .* t .* (x .- t .* center) ./ var
    μ = center .+ OFFSET .* tanh.(odds ./ 2)
    return μ .+ ((WIDTH^2+1) .* t .- 1) .* (x .- t .* μ) ./ var
end

function verify_oracle(d)
    f(x,t) = exact_velocity(x,t,d.a,d.b)
    r = adaptive_integrate_field(f,d.initial;rtol=1e-10,atol=1e-12,max_step=.125)
    err = abs.(vec(r.state)-vec(d.target))
    println("oracle average=",mean(err)," max=",maximum(err)," evaluations=",r.evaluations)
    @assert maximum(err) < 1e-5
end

function make_model(seed)
    return FlowVectorField(1,1;hidden_dim=64,n_hidden=3,time_emb_dim=8,
                           rng=MersenneTwister(seed),T=Float32)
end

function training_batch(rng,noise_rng)
    a = 2f0 .* rand(rng,Float32,1,BATCH) .- 1f0
    b = 2f0 .* rand(rng,Float32,1,BATCH) .- 1f0
    right = rand(rng,Float32,1,BATCH) .< .5f0 .+ .3f0 .* a
    y = .75f0 .* b .+ ifelse.(right,1.6f0,-1.6f0) .+ .3f0 .* randn(rng,Float32,1,BATCH)
    noise = randn(noise_rng,Float32,1,BATCH)
    return y,a,b,noise
end

function train_pair(seed;updates=UPDATES)
    models = map(_->make_model(seed),METHODS)
    @assert all(x.W==y.W && x.b==y.b && x.W!==y.W for (x,y) in zip(models[1].layers,models[2].layers))
    averages = map(copy_flow_field,models)
    opts = map(init_adam,models)
    time_rng = map(_->MersenneTwister(seed+300),METHODS)
    data_rng, noise_rng = MersenneTwister(seed+100), MersenneTwister(seed+200)
    loss = zeros(2)
    for step in 1:updates
        y,a,b,noise = training_batch(data_rng,noise_rng)
        lr = step<=4000 ? .0025f0 : .0007f0
        for i in eachindex(METHODS)
            loss[i] += rf_train_step!(models[i],y,a,b;noise,lr,t_dist=METHODS[i],
                max_grad_norm=2.,opt=opts[i],ema=averages[i],ema_τ=.01,rng=time_rng[i])
        end
        if step%1000==0
            println("training seed=$seed step=$step uniform=",loss[1]/1000,
                    " logit_normal=",loss[2]/1000)
            flush(stdout)
            fill!(loss,0)
        end
    end
    @assert all(o -> o.step==updates,opts)
    return averages
end

function widen(model)
    layers = map(l->DenseLayer(Float64.(l.W),Float64.(l.b),l.σ),model.layers)
    return FlowVectorField(model.time_emb_dim,layers)
end

function metrics(pred,d)
    outputs = reshape(pred,size(d.target))
    ordered = sort(outputs;dims=1)
    qerr = mean(abs.(ordered-d.target))
    inversions = count(<(0),diff(outputs;dims=1))
    calibration = bias = middle = 0.
    for (ys,(a,b)) in zip(eachcol(outputs),d.conditions)
        center = .75b
        calibration += abs(count(>(center),ys)/d.count - (1-mixture_cdf(center,a,b)))
        bias += abs(mean(ys) - (center+OFFSET*.6a))
        middle += count(y->abs(y-center)<.6,ys)/d.count
    end
    n = length(d.conditions)
    return (;qerr,calibration=calibration/n,bias=bias/n,middle=middle/n,inversions)
end

function assess(model,method,seed,d)
    m = widen(model)
    field(x,t) = m(x,t,d.a,d.b)
    reference = rk4_integrate_field(field,d.initial;K=256)
    for (scheme,k,stages) in ((:euler,8,1),(:heun,8,2),(:rk4,16,4),(:rk4,256,4),(:adaptive,0,0))
        if scheme===:adaptive
            r = adaptive_integrate_field(field,d.initial;rtol=5e-7,atol=1e-8,max_step=.25)
            result, calls = r.state,r.evaluations
        else
            result = k==256 ? reference : integrate_field(field,d.initial;K=k,method=scheme)
            calls = k*stages
        end
        @assert all(isfinite,result)
        values = metrics(result,d)
        delta = abs.(reference-result)
        println("result method=$method seed=$seed scheme=$scheme steps=$k evaluations=$calls",
                " qerr=",values.qerr," calibration=",values.calibration," mean_error=",values.bias,
                " middle=",values.middle," inversions=",values.inversions,
                " solver_mean=",mean(delta)," solver_max=",maximum(delta))
        flush(stdout)
    end
end

function run()
    isempty(ARGS) || error("the fixed protocol takes no arguments")
    BLAS.set_num_threads(1)
    println("Julia=",VERSION," threads=",Threads.nthreads()," BLAS=",BLAS.get_num_threads(),
            " updates=$UPDATES batch=$BATCH exposures=",UPDATES*BATCH)
    pairs = [train_pair(seed) for seed in SEEDS]
    println("All training complete. Starting evaluation.")
    d = evaluation(CONDITIONS,256)
    verify_oracle(d)
    for (pair,seed) in zip(pairs,SEEDS), (model,method) in zip(pair,METHODS)
        assess(model,method,seed,d)
    end
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && ConditionalFlowStudy.run()
