function dense(p, key, x)
    weight = p.w[key*".weight"]::Matrix{Float32}
    bias = p.w[key*".bias"]::Vector{Float32}
    y = weight' * x
    y .+= bias
end

function layernorm!(p, key, x)
    g = p.w[key*".weight"]::Vector{Float32}
    b = p.w[key*".bias"]::Vector{Float32}
    for a in eachcol(x)
        μ = sum(a)/length(a)
        v = sum(t -> abs2(t-μ),a)/length(a)
        s = inv(sqrt(v+1f-5))
        a .= (a .- μ) .* s .* g .+ b
    end
    x
end

# The first attention axis is the key position. Padding hides keys, not queries.
function attention(p, key, qin, kin, vin, mask=nothing; cache=nothing)
    w = p.w[key*".in_proj_weight"]::Matrix{Float32}
    b = p.w[key*".in_proj_bias"]::Vector{Float32}
    function project(x,r)
        a = view(w,:,r)' * x
        a .+= view(b,r)
    end
    q = project(qin,1:512)
    k = project(kin,513:1024)
    v = project(vin,1025:1536)
    q .*= 0.125f0
    out = similar(q)
    scores = Matrix{Float32}(undef,size(k,2),size(q,2))
    for head in 0:7
        rows = (1:64) .+ 64head
        mul!(scores,view(k,rows,:)',view(q,rows,:))
        for s in eachcol(scores)
            if !isnothing(mask)
                for i in eachindex(s)
                    mask[i] && (s[i] = -Inf32)
                end
            end
            m = maximum(s)
            s .= exp.(s .- m)
            s .*= inv(sum(s))
        end
        isnothing(cache) || push!(cache,copy(scores))
        mul!(view(out,rows,:),view(v,rows,:),scores)
    end
    isnothing(cache) || append!(cache,(q,k,v,out))
    dense(p,key*".out_proj",out)
end

function feedforward(p,key,x)
    a = dense(p,key*".linear1",x)
    a .= max.(0f0,a)
    dense(p,key*".linear2",a)
end

function encode(p, encoder, x, pos, mask=nothing)
    for i in 0:3
        key = "$encoder.layers.$i"
        q = x + pos
        x .+= attention(p,key*".self_attn",q,q,x,mask)
        layernorm!(p,key*".norm1",x)
        x .+= feedforward(p,key,x)
        layernorm!(p,key*".norm2",x)
    end
    x
end

function decode(p, memory)
    key = "decoder.layers.0"
    pos = p.w["decoder_pos_embed.weight"]::Matrix{Float32}
    x = attention(p,key*".self_attn",pos,pos,zeros(Float32,512,100))
    layernorm!(p,key*".norm1",x)
    x .+= attention(p,key*".multihead_attn",x+pos,memory+p.positions,memory)
    layernorm!(p,key*".norm2",x)
    x .+= feedforward(p,key,x)
    layernorm!(p,key*".norm3",x)
    layernorm!(p,"decoder.norm",x)
end

function normalized_state(p,q)
    length(q) == 14 && all(isfinite,q) || throw(ArgumentError("Expected 14 finite joint coordinates"))
    normalize_input(p,"observation.state",q)
end

function predict(p, rgb, q, z)
    tokens = hcat(dense(p,"encoder_latent_input_proj",z),
                  dense(p,"encoder_robot_state_input_proj",q), vision(p,rgb))
    memory = encode(p,"encoder",tokens,p.positions)
    hidden = decode(p,memory)
    dense(p,"action_head",hidden), hidden
end

"""Predict 100 absolute joint targets from the top RGB view and current state."""
function plan(p::Policy, rgb, q::AbstractVector)
    a, _ = predict(p,rgb,normalized_state(p,q),zeros(Float32,32))
    a .* p.stats["action.std"] .+ p.stats["action.mean"]
end

"""CVAE forward pass and output-head gradient in evaluation mode, using a supplied latent noise draw."""
function objective(p::Policy, rgb, q::AbstractVector, actions::AbstractMatrix;
                   valid_steps=100, noise=zeros(Float32,32))
    1 <= valid_steps <= 100 && valid_steps isa Integer || throw(ArgumentError("Expected 1–100 valid steps"))
    size(actions) == (14,100) && all(isfinite,actions) || throw(ArgumentError("Expected 14×100 targets"))
    noise isa AbstractVector && length(noise) == 32 && all(isfinite,noise) || throw(ArgumentError("Expected 32 noise values"))
    qn = normalized_state(p,q)
    target = normalize_input(p,"action",actions)
    input = hcat(p.w["vae_encoder_cls_embed.weight"],dense(p,"vae_encoder_robot_state_input_proj",qn),
                 dense(p,"vae_encoder_action_input_proj",target))
    padding = (1:102) .> (2+valid_steps)
    pos = reshape(p.w["vae_encoder_pos_enc"],512,102)
    cls = encode(p,"vae_encoder",input,pos,padding)[:,1]
    params = dense(p,"vae_encoder_latent_output_proj",cls)
    mu, logvar = params[1:32], params[33:64]
    z = mu .+ exp.(logvar ./ 2f0) .* Float32.(noise)
    prediction, hidden = predict(p,rgb,qn,z)
    diff = prediction .- target
    diff[:,valid_steps+1:end] .= 0
    l1 = sum(abs,diff)/length(diff)
    kl = -0.5f0 * sum(@. 1f0 + logvar - mu^2 - exp(logvar))
    grad = sign.(diff) ./ length(diff)
    (; mu, logvar, l1, kl, total=l1+10f0*kl, weight_grad=hidden*grad', bias_grad=vec(sum(grad,dims=2)))
end
