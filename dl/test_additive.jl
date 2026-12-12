# Explicitly gather the visible keys, then differentiate the normalized
# exponential analytically. Sum contributions where a mask is broadcast.
function additive_reference(scores, mask, cotangent)
    K,Q,H,B = size(scores)
    w = zeros(Float64,size(scores))
    ds = zeros(Float64,size(scores))
    dm = zeros(Float64,size(mask))
    index(k,q,h,b) = if ndims(mask)==2
        CartesianIndex(k,q)
    elseif ndims(mask)==3
        CartesianIndex(k,min(q,size(mask,2)),min(b,size(mask,3)))
    else
        CartesianIndex(k,min(q,size(mask,2)),min(h,size(mask,3)),min(b,size(mask,4)))
    end
    for b in 1:B, h in 1:H, q in 1:Q
        visible = [k for k in 1:K if mask[index(k,q,h,b)] != -Inf]
        isempty(visible) && continue
        logits = [Float64(scores[k,q,h,b])+Float64(mask[index(k,q,h,b)]) for k in visible]
        p = exp.(logits .- maximum(logits))
        p ./= sum(p)
        avg = sum(p[i]*cotangent[k,q,h,b] for (i,k) in enumerate(visible))
        for (i,k) in enumerate(visible)
            w[k,q,h,b] = p[i]
            ds[k,q,h,b] = p[i]*(cotangent[k,q,h,b]-avg)
            dm[index(k,q,h,b)] += ds[k,q,h,b]
        end
    end
    return w,ds,dm
end

@testset "Additive masks block weights and gradients before normalization" begin
    JT = JuliaFunTransformers
    rng = MersenneTwister(3671)
    K,Q,H,B = 5,3,2,4
    scores = randn(rng,K,Q,H,B)
    cotangent = randn(rng,K,Q,H,B)
    for shape in ((K,Q), (K,1,B), (K,Q,1), (K,Q,B), (K,Q,H,1), (K,1,H,B), (K,Q,H,B))
        mask = randn(rng,shape)
        selectdim(mask,1,1) .= -Inf
        selectdim(reshape(mask,K,:),2,1) .= -Inf
        expected,ds,dm = additive_reference(scores,mask,cotangent)
        weights = JT._attention_weights(scores,mask,H,B)
        grad = Flux.gradient((s,m) -> sum(cotangent .* JT._attention_weights(s,m,H,B)),scores,mask)
        @test all(isfinite,weights) && all(g->all(isfinite,g),grad)
        @test weights ≈ expected atol=5e-15
        @test grad[1] ≈ ds atol=5e-15
        @test grad[2] ≈ dm atol=5e-15
        @test all(iszero,grad[2][mask .== -Inf])
        @test all(iszero,weights[:,1,1,1]) && all(iszero,grad[1][:,1,1,1])
    end

    for T in (Float16,Float32,Float64)
        x = T.(scores)
        zero_mask = fill(T(-Inf),K,Q)
        y = JT._attention_weights(x,zero_mask,H,B)
        @test eltype(y) === T && all(iszero,y)
        gs,gm = Flux.gradient((s,m)->sum(JT._attention_weights(s,m,H,B)),x,zero_mask)
        @test all(iszero,gs) && all(iszero,gm)
        mask = T.(randn(rng,K,Q))
        reference = first(additive_reference(x,mask,cotangent))
        @test JT._attention_weights(x,mask,H,B) ≈ reference atol=5eps(T)
        hard = rand(rng,Bool,K,Q)
        hard[:,1] .= true
        @test JT._attention_weights(x,ifelse.(hard,T(-Inf),zero(T)),H,B) ≈
              JT._attention_weights(x,hard,H,B) atol=5eps(T)
    end

    # Large negative finite offsets are still soft biases. Accumulating
    # Float16 logits in half precision would turn this column into all -Inf.
    half = reshape(Float16[-65000,-65000,-65000],3,1,1,1)
    bias = reshape(Float16[-501,-502,-503],3,1)
    @test JT._attention_weights(half,bias,1,1) ≈
          first(additive_reference(half,bias,ones(size(half)))) atol=5eps(Float16)
end

@testset "Additive blocks in a full attention layer with learned bias" begin
    rng = MersenneTwister(3604)
    proj = identity
    q = randn(rng,4,3,2)
    k = randn(rng,4,5,2)
    v = randn(rng,4,5,2)
    table = randn(rng,5,2)
    mask = zeros(5,3,2,2)
    mask[:,1,:,:] .= -Inf
    mask[2,:,:,:] .= -Inf
    mask[:,2,2,1] .= -Inf
    mask[4,3,1,2] = -1.5
    function apply(x,y,z,r,m)
        layer = MultiHeadAttentionBlock(proj,proj,proj,proj,proj,2,2,nothing,r)
        return layer(x,y,z;mask=m)
    end
    out = apply(q,k,v,table,mask)
    @test all(isfinite,out) && all(iszero,out[:,1,:])
    @test all(iszero,out[3:4,2,1])
    changed = copy(v)
    changed[:,2,:] .+= 1e6
    @test apply(q,k,changed,table,mask) == out
    weight = randn(rng,size(out))
    loss(x,y,z,r,m) = sum(weight .* apply(x,y,z,r,m))
    dq,dk,dv,dr,dm = Flux.gradient(loss,q,k,v,table,mask)
    @test all(x->all(isfinite,x),(dq,dk,dv,dr,dm))
    @test all(iszero,dq[:,1,:]) && all(iszero,dq[3:4,2,1])
    @test all(iszero,dk[:,2,:]) && all(iszero,dv[:,2,:])
    @test all(iszero,dm[mask .== -Inf])
    @test !iszero(dr)
    delta = randn(rng,size(table))
    fd = (loss(q,k,v,table+1e-5delta,mask)-loss(q,k,v,table-1e-5delta,mask))/2e-5
    @test sum(delta .* dr) ≈ fd atol=1e-8
end

@testset "Extreme finite additive scores keep their relative differences" begin
    JT = JuliaFunTransformers
    for T in (Float16,Float32,Float64)
        m = floatmax(T)
        scores = reshape(T[m m m; -m -m -m; m m/2 1; -m m 1; 1 2 3; m m m]',3,6,1,1)
        mask = collect(T[2 -1 -2; -m -m -Inf; m m 0; m -m 0; m m m; -Inf -Inf -Inf]')
        mask[:,6] .= T(-Inf)
        weights = JT._attention_weights(scores,mask,1,1)
        reference = zeros(Float64,3,6)
        setprecision(BigFloat,2304) do
            for i in 1:5
                x = BigFloat.(scores[:,i,1,1]) + BigFloat.(mask[:,i])
                p = exp.(x .- maximum(x))
                reference[:,i] = p ./ sum(p)
            end
        end
        @test all(isfinite,weights)
        @test weights[:,:,1,1] ≈ reference atol=8eps(T)
        dy = reshape(T.(1:18),3,6,1,1) ./ T(4)
        ds,dm = Flux.gradient((x,m)->sum(dy .* JT._attention_weights(x,m,1,1)),scores,mask)
        gradient = reference .* (dy[:,:,1,1] .- sum(reference .* dy[:,:,1,1];dims=1))
        @test ds[:,:,1,1] ≈ gradient atol=12eps(T)
        @test dm ≈ gradient atol=12eps(T)
        @test all(iszero,dm[mask .== -Inf])
    end
end
