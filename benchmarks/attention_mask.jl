# Compare a vectorized additive attention pass and both derivatives with
# separately gathered visible keys normalized in 2,304-bit arithmetic.
using Random, Flux
include(joinpath(@__DIR__,"..","dl","transformer_final.jl"))
using .JuliaFunTransformers
function audit(T,power,seed,n=2048)
    rng=MersenneTwister(seed)
    score=randn(rng,T,6,n)
    mask=randn(rng,T,6,n)
    coeff=randn(rng,T,6,n)
    for i in 1:n
        huge=T(2)^rand(rng,1:power)
        h = (isodd(i) ? -1 : 1)*huge
        family=mod1(i,8)
        if family==1
            score[:,i].=h
        elseif family==2
            mask[:,i].=h
        elseif family==3
            score[:,i] .*= h/8
            mask[1:3,i] .= .-score[1:3,i]
        elseif family==4
            mask[1:2,i].=-floatmax(T)
            score[1:2,i].=-floatmax(T)
            mask[3:end,i].=-Inf
        elseif family==5
            score[:,i].=floatmax(T)
            mask[:,i].=T.((1:6)./6).*floatmax(T)
        elseif family==6
            mask[:,i] .*= h/8
            score[:,i] .*= h/8
        elseif family==7
            mask[:,i].=-Inf
        end
        for k in 1:6
            rand(rng)<0.2 && (mask[k,i]=-Inf)
        end
    end
    f(x,m)=JuliaFunTransformers._attention_weights(reshape(x,6,n,1,1),m,1,1)[:,:,1,1]
    pred=f(score,mask)
    ds,dm=Flux.gradient((x,m)->sum(f(x,m).*coeff),score,mask)
    expected = zeros(Float64,6,n)
    for i in 1:n
        idx=findall(isfinite,mask[:,i])
        isempty(idx) && continue
        z=BigFloat.(score[idx,i])+BigFloat.(mask[idx,i])
        v=exp.(z .- maximum(z))
        expected[idx,i].=v ./ sum(v)
    end
    g=expected .* (coeff .- sum(expected.*coeff;dims=1))
    a=maximum(abs,pred-expected)
    b=maximum(abs,ds-g)
    c=maximum(abs,dm-g)
    println("T=$T seed=$seed columns=$n max_weight_error=$a max_score_error=$b max_mask_error=$c")
    @assert maximum((a,b,c)) <= 8eps(T)
    @assert all(iszero,dm[mask .== -Inf])
end
setprecision(BigFloat,2304) do
    audit(Float16,15,982)
    audit(Float32,127,983)
    audit(Float64,1023,984)
end
