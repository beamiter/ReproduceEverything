"""Split G1 actor. The two official exports use different velocity thresholds."""
struct Student{P}
    params::P
    threshold::Float32
end

"""Initialise the complete RPL depth student with fresh parameters."""
function random_student(rng=Random.default_rng())
    weights(m,n) = randn(rng,Float32,m,n) .* sqrt(2f0/(m+n))
    dense(m,n) = (w=weights(m,n), b=zeros(Float32,m))
    norm64() = (w=ones(Float32,64), b=zeros(Float32,64))
    conv(m,n) = (w=randn(rng,Float32,4,4,n,m) .* sqrt(2f0/(16*n)), b=zeros(Float32,m))
    camera() = (conv(16,2),conv(32,16),conv(32,32))
    block() = (norm1=norm64(), qkv=dense(192,64), out=dense(64,64), norm2=norm64(),
               up=dense(256,64), down=dense(64,256))
    head(m,n) = (dense(512,n),dense(256,512),dense(256,256),dense(128,256),dense(m,128))
    p = (front=camera(), back=camera(), vision=dense(64,36), state=dense(64,115),
         vision_pos=0.02f0 .* randn(rng,Float32,64,32), state_pos=0.02f0 .* randn(rng,Float32,64,5),
         blocks=ntuple(_ -> block(),4), lower=head(15,639), upper=head(14,575))
    return Student(p,0.2f0)
end

_student_dense(p,x) = p.w * x .+ p.b
function _student_head(layers,x)
    for i in 1:4
        x = NNlib.elu.(_student_dense(layers[i],x))
    end
    return _student_dense(layers[5],x)
end

function _depth_tokens(layers,x)
    for i in 1:3
        layer = layers[i]
        x = NNlib.conv(x,layer.w; stride=2,pad=1,flipped=true) .+ reshape(layer.b,1,1,:,1)
        i < 3 && (x = NNlib.relu.(x))
    end
    # Channels, not spatial locations, index the 32 visual tokens.
    return reshape(x,18,32,:)
end

"""Front and rear depth gates. Only the commanded forward velocity is used."""
function vision_mask(vx, threshold=0.2f0)
    gate(v) = ifelse(v < 0.1f0, zero(v), v)
    front = gate.(1f0 .- NNlib.sigmoid.(4f0 .* (.-vx .- threshold)))
    back = gate.(1f0 .- NNlib.sigmoid.(4f0 .* (vx .- threshold)))
    return (;front,back)
end

function _token_norm(p,x)
    centered = x .- mean(x; dims=1)
    z = centered ./ sqrt.(mean(abs2,centered; dims=1) .+ 1f-5)
    return p.w .* z .+ p.b
end

function _self_attention(p,x)
    # x is 64 × (37 * batch). Keep token and head order independent of batch.
    batch = size(x,2) ÷ 37
    packed = _student_dense(p.qkv,_token_norm(p.norm1,x))
    heads(rows) = reshape(permutedims(reshape(packed[rows,:],16,4,37,batch),
                                      (1,3,2,4)),16,37,:)
    q,k,v = heads(1:64), heads(65:128), heads(129:192)
    scores = NNlib.batched_mul(NNlib.batched_transpose(k),q) .* 0.25f0
    att = NNlib.batched_mul(v, NNlib.softmax(scores; dims=1))
    merged = reshape(permutedims(reshape(att,16,37,4,batch),(1,3,2,4)),64,:)
    y = x .+ _student_dense(p.out,merged)
    z = NNlib.gelu_erf.(_student_dense(p.up,_token_norm(p.norm2,y)))
    return y .+ _student_dense(p.down,z)
end

function _student_forward(p,threshold,state,depth,velocity,upper)
    b = size(state,2)
    frames = reshape(depth,48,27,2,2,b)  # width, height, camera, time, batch
    mask = vision_mask(reshape(velocity[1,:],1,1,b),threshold)
    front = _depth_tokens(p.front,frames[:,:,1,:,:]) .* mask.front
    back = _depth_tokens(p.back,frames[:,:,2,:,:]) .* mask.back
    vision = _student_dense(p.vision,reshape(vcat(front,back),36,:))
    obs = _student_dense(p.state,reshape(state,115,:))
    tokens = cat(reshape(vision,64,32,b) .+ p.vision_pos,
                 reshape(obs,64,5,b) .+ p.state_pos; dims=2)
    x = reshape(tokens,64,:)
    for block in p.blocks
        x = _self_attention(block,x)
    end
    lower = _student_head(p.lower,vcat(x[:,37:37:end],state))
    return vcat(lower, _student_head(p.upper,upper))
end

function _check_batch(x, rows, batch)
    size(x) == (rows,batch) && batch > 0 || throw(DimensionMismatch("expected $rows × $batch"))
    all(isfinite,x) || throw(ArgumentError("non-finite RPL inputs"))
    return x isa Matrix{Float32} ? x : Matrix{Float32}(x)
end

"""
    student_action(student, state, depth, velocity; upper=state)

Infer 29 motor-order actions. Pass vectors or columns of a batch. Each column
has 575 state, 5184 normalised depth and 2 commanded velocity entries. The
upper body can take a different history, as in the ONNX two-input signature.
"""
function student_action(s::Student,state::AbstractMatrix,depth::AbstractMatrix,
                        velocity::AbstractMatrix; upper=state)
    b = size(state,2)
    return _student_forward(s.params,s.threshold,_check_batch(state,575,b),
        _check_batch(depth,5184,b),_check_batch(velocity,2,b),_check_batch(upper,575,b))
end

function student_action(s::Student,state::AbstractVector,depth::AbstractVector,
                        velocity::AbstractVector; upper=state)
    vec(student_action(s,reshape(state,:,1),reshape(depth,:,1),reshape(velocity,:,1);
                       upper=reshape(upper,:,1)))
end
student_action(s::Student,obs) = student_action(s,obs.actor_state_obs,obs.perception_obs,obs.command_lin_vel_obs)

include("inference.jl")
