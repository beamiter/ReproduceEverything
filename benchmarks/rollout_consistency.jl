# julia --startup-file=no --project=rl benchmarks/rollout_consistency.jl [--smoke]
# Both existing project environments are required. No package changes.
using Random, Statistics, Flux
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
insert!(LOAD_PATH,2,joinpath(@__DIR__,"..","exp"))
try
    include(joinpath(@__DIR__,"..","exp","exp_final.jl"))
finally
    deleteat!(LOAD_PATH,2)
end
const R = JuliaFunRL
const E = JuliaFunExperiments

# Independent direct TD residual recursion in 256-bit arithmetic.
function reference(r,v,nv,terminal,truncated,valid,γ,λ,normalize)
    a,y = zeros(BigFloat,size(r)),zeros(BigFloat,size(r))
    for b in axes(r,2)
        running = BigFloat(0)
        for t in reverse(axes(r,1))
            if !valid[t,b]
                running = BigFloat(0)
                continue
            end
            d = BigFloat(r[t,b])-v[t,b]
            if !terminal[t,b] && γ>0
                d += BigFloat(γ)*nv[t,b]
            end
            running = terminal[t,b] || truncated[t,b] ? d : d + BigFloat(γ)*λ*running
            a[t,b] = running
            y[t,b] = running + v[t,b]
        end
    end
    if normalize && any(valid)
        differences = a[valid] .- mean(a[valid])
        stddev = sqrt(mean(abs2,differences))
        a[valid] .= stddev<=1e-8 ? 0 : differences ./ stddev
    end
    return Float32.(a),Float32.(y)
end

function check_returns(n)
    rng = MersenneTwister(469)
    worst = 0.
    for i in 1:n
        shape = (rand(rng,1:24),rand(rng,1:8))
        γ,λ = rand(rng,(0f0,0.5f0,0.95f0,1f0)),rand(rng,(0f0,0.7f0,1f0))
        terminal = rand(rng,shape...).<0.12
        truncated = rand(rng,shape...).<0.19
        valid = rand(rng,shape...).>0.2
        r,v,nv = (randn(rng,shape...) for _ in 1:3)
        if i%4==0
            # When λ=1 adjacent critic values cancel, even for huge offsets.
            γ,λ = 1f0,1f0
            v .= 1e30
            nv .= 1e30
            for b in axes(valid,2),t in axes(valid,1)
                (t==size(valid,1) || !valid[t+1,b] || truncated[t,b]) && (terminal[t,b]=true)
            end
        end
        r[.!valid].=NaN
        v[.!valid].=NaN
        nv[terminal .| .!valid].=NaN
        iszero(γ) && fill!(nv,NaN)
        for normalize in (false,true)
            opts = (;valid,truncated,discount=γ,lambda=λ,normalize)
            actual = R.generalized_advantages(r,v,nv,terminal;opts...)
            @assert actual==E.generalized_advantages(r,v,nv,terminal;opts...)
            expected = reference(r,v,nv,terminal,truncated,valid,γ,λ,normalize)
            for (x,y) in zip(actual,expected)
                @assert size(x)==shape && all(isfinite,x)
                @assert all(iszero,x[.!valid])
                delta = maximum(abs.(Float64.(x).-y)./max.(1.,abs.(y)))
                @assert delta<=2e-6 "sample=$i shape=$shape normalize=$normalize error=$delta"
                worst = max(worst,delta)
            end
        end
    end
    println("GAE seed=469 cases=",2n," largest scaled error=",worst)
end

function check_categorical(n)
    rng = MersenneTwister(470)
    for _ in 1:n
        count,batch = rand(rng,(11,51,101)),rand(rng,1:9)
        support = collect(range(-10f0,10f0;length=count))
        p = rand(rng,Float32,count,batch)
        p ./= sum(p;dims=1)
        terminal = rand(rng,Bool,batch)
        rewards = randn(rng,batch).*5
        steps = rand(rng,1:6,batch)
        γ = rand(rng,(0f0,0.95f0,1f0))
        discounts = Float64(γ) .^ steps
        p[:,terminal].=NaN32
        a = R.c51_projection(p,rewards,terminal,support;discount=γ,n_steps=steps)
        b = E.c51_projection(p,rewards,terminal,support;bootstrap_discounts=discounts)
        @assert a==b && all(>=(0),a)
        for j in 1:batch
            expected = terminal[j] ? clamp(rewards[j],-10.,10.) :
                sum(p[k,j]*clamp(rewards[j]+discounts[j]*support[k],-10.,10.) for k in 1:count)
            @assert abs(sum(a[:,j])-1)<=2e-6
            @assert abs(sum(Float64.(a[:,j]).*support)-expected)<=5e-6
        end
    end
    println("C51 seed=470 batches=",n)
end

# Check masked objectives and their pullbacks against compact valid data.
function check_policy(n)
    rng = MersenneTwister(471)
    worst = 0.
    for i in 1:n
        shape = (1,6,4)
        keep = rand(rng,shape...).>0.3
        keep[1,1,1],keep[1,end,end] = true,false
        active = vec(keep)
        ids = rand(rng,1:5,6,4)
        logits = randn(rng,5,6,4)
        actions = Float64.(reshape(1:5,:,1,1) .== reshape(ids,shape))
        current = sum(Flux.logsoftmax(logits;dims=1).*actions;dims=1)
        old = current .+ 0.5randn(rng,shape...)
        reference = current .+ 0.2randn(rng,shape...)
        v,prior,returns,adv = (randn(rng,shape...) for _ in 1:4)
        for array in (logits,actions,current,old,reference,v,prior,returns,adv)
            reshape(array,size(array,1),:)[:,.!active] .= NaN
        end
        live(x) = reshape(x,size(x,1),:)[:,active]
        a = vec(ids)[active]
        masked(x,y) = E.ppo_objective(x,actions,old,adv,y,prior,returns,keep;
                                      clip_ratio=0.2f0,value_clip=0.2f0).loss
        packed(x,y) = R.ppo_loss(x,y,a,old[keep],prior[keep],returns[keep],adv[keep];
                                 clip_ratio=0.2f0,value_clip=0.2f0).loss
        left,(gx,gy) = Flux.withgradient(masked,logits,v)
        right,(hx,hy) = Flux.withgradient(packed,live(logits),v[keep])
        @assert isapprox(left,right;atol=2e-9)
        @assert all(iszero,reshape(gx,5,:)[:,.!active]) && all(iszero,gy[.!keep])
        worst = max(worst,maximum(abs,live(gx)-hx),maximum(abs,gy[keep]-hy))
        grouped(x) = E.grpo_objective(x,old,reference,adv,keep;clip_ratio=0.2f0)
        selected(x) = R.grpo_loss(x,old[keep],reference[keep],adv[keep];clip_ratio=0.2f0)
        u,(gu,) = Flux.withgradient(grouped,current)
        w,(gw,) = Flux.withgradient(selected,current[keep])
        @assert isapprox(u,w;atol=2e-9)
        @assert all(iszero,gu[.!keep])
        worst = max(worst,maximum(abs,gu[keep]-gw))
        # A directional difference also checks the shared formula.
        h = 1e-6
        direction = randn(rng,size(logits)...)
        numeric = (masked(logits+h*direction,v)-masked(logits-h*direction,v))/(2h)
        @assert isapprox(sum(gx.*direction),numeric;atol=5e-7)
        @assert worst < 2e-8
    end
    println("PPO and GRPO seed=471 masked batches=",n," maximum gradient difference=",worst)
end

isempty(ARGS) || ARGS == ["--smoke"] || error("use --smoke for fewer fixtures")
setprecision(BigFloat,256) do
    check_returns(isempty(ARGS) ? 2000 : 32)
end
check_categorical(isempty(ARGS) ? 2000 : 32)
check_policy(isempty(ARGS) ? 50 : 2)
