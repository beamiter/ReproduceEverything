# Each trainable projection is used once in the ACT graph. Its pullback writes
# a named parameter gradient and returns the input gradient to the previous layer.
function dense_back!(g,p,key,x,dy)
    g[key*".weight"] = x * dy'
    g[key*".bias"] = vec(sum(dy,dims=2))
    p.w[key*".weight"] * dy
end

function record_norm(p,g,key,x)
    μ = sum(x,dims=1) ./ size(x,1)
    centered = x .- μ
    r = inv.(sqrt.(sum(abs2,centered,dims=1) ./ size(x,1) .+ 1f-5))
    z = centered .* r
    function back(dy)
        g[key*".weight"] = vec(sum(z .* dy,dims=2))
        g[key*".bias"] = vec(sum(dy,dims=2))
        h = dy .* p.w[key*".weight"]
        a = sum(h,dims=1) ./ size(x,1)
        b = sum(h .* z,dims=1) ./ size(x,1)
        (h .- a .- z .* b) .* r
    end
    layernorm!(p,key,copy(x)), back
end

function record_attention(p,g,key,qin,kin,vin,mask=nothing)
    cache = Matrix{Float32}[]
    out = attention(p,key,qin,kin,vin,mask;cache)
    function back(dout)
        q,k,v,mixed = cache[9:12]
        da = dense_back!(g,p,key*".out_proj",mixed,dout)
        dq, dk, dv = similar(q),similar(k),similar(v)
        ds = similar(cache[1])
        for i in 1:8
            rows = 64(i-1)+1:64i
            a = cache[i]
            mul!(view(dv,rows,:),view(da,rows,:),a')
            mul!(ds,view(v,rows,:)',view(da,rows,:))
            for (s,y) in zip(eachcol(ds),eachcol(a))
                center = dot(s,y)
                s .= (s .- center).*y
            end
            mul!(view(dk,rows,:),view(q,rows,:),ds')
            mul!(view(dq,rows,:),view(k,rows,:),ds)
        end
        dq .*= 0.125f0
        g[key*".in_proj_weight"] = hcat(qin*dq',kin*dk',vin*dv')
        g[key*".in_proj_bias"] = vcat((vec(sum(d,dims=2)) for d in (dq,dk,dv))...)
        w = p.w[key*".in_proj_weight"]::Matrix{Float32}
        view(w,:,1:512)*dq,view(w,:,513:1024)*dk,view(w,:,1025:1536)*dv
    end
    out, back
end

function record_ff(p,g,key,x)
    a = dense(p,key*".linear1",x)
    a .= max.(a,0f0)
    function back(dy)
        da = dense_back!(g,p,key*".linear2",a,dy)
        da .*= a .> 0
        dense_back!(g,p,key*".linear1",x,da)
    end
    dense(p,key*".linear2",a),back
end

function record_encoder_layer(p,g,key,x,pos,mask)
    u = x+pos
    a,att = record_attention(p,g,key*".self_attn",u,u,x,mask)
    v,norm1 = record_norm(p,g,key*".norm1",x+a)
    b,ff = record_ff(p,g,key,v)
    y,norm2 = record_norm(p,g,key*".norm2",v+b)
    function back(dy)
        d = norm2(dy)
        h = norm1(d+ff(d))
        dq,dk,dv = att(h)
        h+dq+dk+dv, dq+dk
    end
    y, back
end

function record_encoder(p,g,encoder,x,pos,mask=nothing)
    tape = Function[]
    for i in 0:3
        x,reverse_layer = record_encoder_layer(p,g,"$encoder.layers.$i",x,pos,mask)
        push!(tape,reverse_layer)
    end
    function back(d)
        dp = zeros(Float32,size(pos))
        for f in Iterators.reverse(tape)
            d,t = f(d)
            dp .+= t
        end
        d,dp
    end
    x,back
end

function record_decoder(p,g,memory)
    key = "decoder.layers.0"
    pos = p.w["decoder_pos_embed.weight"]::Matrix{Float32}
    a,self = record_attention(p,g,key*".self_attn",pos,pos,zeros(Float32,512,100))
    v,n1 = record_norm(p,g,key*".norm1",a)
    b,cross = record_attention(p,g,key*".multihead_attn",v+pos,memory+p.positions,memory)
    u,n2 = record_norm(p,g,key*".norm2",v+b)
    c,ff = record_ff(p,g,key,u)
    z,n3 = record_norm(p,g,key*".norm3",u+c)
    y,final = record_norm(p,g,"decoder.norm",z)
    function back(dy)
        du = n3(final(dy))
        dv = n2(du+ff(du))
        dq,dk,dval = cross(dv)
        dq0,dk0,_ = self(n1(dv+dq))
        g["decoder_pos_embed.weight"] = dq+dq0+dk0
        dk+dval,dk
    end
    y,back
end
