"""Independent three-RGB-frame policy; original VisualDrivingPolicy is unchanged."""
struct CausalVisualPolicy{E,H}
    encoder::E
    head::H
    image_size::Tuple{Int,Int}
end
Flux.@layer CausalVisualPolicy trainable=(encoder,head)

function causal_policy(base::VisualDrivingPolicy)
    size(base.encoder[1].weight)==(5,5,3,8)||error("original CNN required")
    conv=Conv((5,5),9=>8,relu;stride=2,pad=2)
    for at in (1:3,4:6,7:9);conv.weight[:,:,at,:].=base.encoder[1].weight./3f0;end
    conv.bias.=base.encoder[1].bias
    encoder=Chain(conv,(deepcopy(base.encoder[i]) for i in 2:5)...)
    CausalVisualPolicy(encoder,deepcopy(base.head),base.image_size)
end
function history_actions(model::CausalVisualPolicy,images,speeds,commands)
    size(images,1)==64&&size(images,2)==40&&size(images,3)==9||error("three oldest-to-current RGB frames required")
    features=model.encoder(images)
    tanh.(model.head(vcat(features,reshape(speeds,1,:)./8f0,commands)))
end
history_loss(m,x,v,y,c)=mean(abs2,reshape(Float32[1,.2],2,1).*(history_actions(m,x,v,c).-y))
repeat_current(x)=cat(x[:,:,7:9,:],x[:,:,7:9,:],x[:,:,7:9,:];dims=3)

mutable struct CausalRGBBuffer
    episode::String
    frames::Vector{Int}
    times::Vector{Float64}
    images::Vector{Array{Float32,3}}
end
CausalRGBBuffer()=CausalRGBBuffer("",Int[],Float64[],Array{Float32,3}[])
function begin_episode!(b::CausalRGBBuffer,episode::AbstractString)
    isempty(episode)&&error("explicit episode identity required")
    b.episode=String(episode);empty!(b.frames);empty!(b.times);empty!(b.images);b
end
function push_history!(b::CausalRGBBuffer,image,frame::Int,timestamp;episode::AbstractString)
    !isempty(b.episode)&&episode==b.episode||error("history requires explicit reset; no cross-episode reuse")
    size(image)==(64,40,3)&&all(x->isfinite(x)&&0<=x<=1,image)&&isfinite(timestamp)||error("invalid actual RGB frame")
    if !isempty(b.frames)
        frame==last(b.frames)+1||error("stale, skipped or noncausal camera frame")
        abs(Float64(timestamp)-last(b.times)-.05)<1e-5||error("camera history timestamp gap")
    end
    push!(b.frames,frame);push!(b.times,Float64(timestamp));push!(b.images,copy(image))
    if length(b.frames)>3;popfirst!(b.frames);popfirst!(b.times);popfirst!(b.images);end
    ids=[max(1,length(b.images)-2),max(1,length(b.images)-1),length(b.images)]
    cat((b.images[i] for i in ids)...;dims=3)
end
"""Online boundary: stop the owned session if image chronology/input is invalid."""
function checked_history!(session,b,image,frame,timestamp;episode)
    try
        push_history!(b,image,frame,timestamp;episode)
    catch
        JuliaFunE2E.emergency_stop_carla!(session);rethrow()
    end
end
