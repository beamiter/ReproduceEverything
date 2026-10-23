"""Small raw-pixel CNN and action head; every layer is trained end to end."""
struct VisualDrivingPolicy{E,H}
    encoder::E
    head::H
    image_size::Tuple{Int,Int}
end
Flux.@layer VisualDrivingPolicy trainable=(encoder,head)

function VisualDrivingPolicy(;image_size=(64,40),navigation::Bool=false)
    image_size==(64,40) || throw(ArgumentError("current CNN expects 64×40 RGB"))
    encoder=Chain(Conv((5,5),3=>8,relu;stride=2,pad=2),
                  Conv((3,3),8=>16,relu;stride=2,pad=1),
                  Conv((3,3),16=>16,relu;stride=2,pad=1),
                  Flux.flatten,Dense(8*5*16=>48,relu))
    head=Chain(Dense((navigation ? 52 : 49)=>32,relu),Dense(32=>2))
    VisualDrivingPolicy(encoder,head,image_size)
end

function visual_actions(m::VisualDrivingPolicy,images::AbstractArray,speeds::AbstractArray,commands=nothing)
    features=m.encoder(images)
    context=vcat(features,reshape(speeds,1,:)./8f0)
    commands!==nothing && (context=vcat(context,commands))
    raw=m.head(context)
    # Normalized steering and signed drive signal; actuator mapping is external.
    tanh.(raw)
end

function (m::VisualDrivingPolicy)(obs::VisualObservation)
    size(obs.image)==(m.image_size...,3) || throw(DimensionMismatch("camera/model shape mismatch"))
    # Validate even direct struct construction; black frames are valid ablations.
    visual_observation(obs.image,obs.speed)
    action=visual_actions(m,reshape(obs.image,size(obs.image)...,1),Float32[obs.speed])
    return Float32[action[1,1],action[2,1]]
end

function _visual_loss(m,images,speeds,labels,commands=nothing)
    weights=reshape(Float32[1,0.2],2,1)
    mean(abs2,weights.*(visual_actions(m,images,speeds,commands).-labels))
end

function fit_visual_policy!(model::VisualDrivingPolicy,data;epochs::Int=24,batchsize::Int=64,
                            lr::Real=0.001f0,seed::Integer=1234,flip_augmentation::Bool=false,photometric_augmentation::Bool=false,
                            color_augmentation::Bool=false,batch_audit=nothing,input_transform=identity,network_audit=nothing,epoch_order=nothing)
    data.split===:train || throw(ArgumentError("fit accepts only train split"))
    epochs>0 && batchsize>0 && isfinite(lr) && lr>0 || throw(ArgumentError("invalid training settings"))
    ndims(data.images)==4 && size(data.images)[1:3]==(model.image_size...,3) ||
        throw(DimensionMismatch("training image/model mismatch"))
    n=size(data.images,4)
    n>0 || throw(ArgumentError("empty training data"))
    length(data.speeds)==n && size(data.labels)==(2,n) || throw(DimensionMismatch("training batch mismatch"))
    all(x->isfinite(x)&&0<=x<=1,data.images) && all(x->isfinite(x)&&0<=x<=15,data.speeds) &&
        all(x->isfinite(x)&&abs(x)<=1,data.labels) || throw(ArgumentError("invalid training measurements"))
    commands=hasproperty(data,:commands) ? data.commands : nothing
    if commands!==nothing
        size(commands)==(3,n) && all(x->x in (0f0,1f0),commands) && all(==(1f0),sum(commands;dims=1)) ||
            throw(ArgumentError("navigation must be left/straight/right one-hot"))
    end
    size(model.head[1].weight,2)==(commands===nothing ? 49 : 52) || throw(DimensionMismatch("navigation/model mismatch"))
    rng=MersenneTwister(seed)
    # Independent stream keeps sample order and existing exposure jitter exactly
    # matched between a continued-training control and a color-augmented arm.
    color_rng=MersenneTwister(seed+1_000_003)
    initial_cnn_weight=copy(model.encoder[1].weight)
    opt=Flux.setup(Flux.Adam(Float32(lr)),model)
    losses=Float32[]
    first_gradient_norm=nothing
    for epoch in 1:epochs
        order=epoch_order===nothing ? randperm(rng,n) : epoch_order(epoch,rng,n)
        order isa AbstractVector{<:Integer} && length(order)==n && all(i->1<=i<=n,order) ||
            throw(ArgumentError("epoch order must supply n valid sample indices; repeats are explicit sampling weights"))
        total=0f0
        for at in 1:batchsize:n
            indices=order[at:min(at+batchsize-1,n)]
            x,v,y=data.images[:,:,:,indices],data.speeds[indices],data.labels[:,indices]
            c=commands===nothing ? nothing : commands[:,indices]
            if photometric_augmentation
                # Train-only camera exposure jitter: geometry/labels unchanged.
                gains=reshape(.8f0.+.4f0.*rand(rng,Float32,length(indices)),1,1,1,:)
                offsets=reshape(-.08f0.+.16f0.*rand(rng,Float32,length(indices)),1,1,1,:)
                x=clamp.(x.*gains.+offsets,0f0,1f0)
            end
            batch_audit!==nothing && batch_audit(epoch,indices,x)
            if color_augmentation
                gains=reshape(.6f0.+.8f0.*rand(color_rng,Float32,3,length(indices)),1,1,3,:)
                offsets=reshape(-.08f0.+.16f0.*rand(color_rng,Float32,3,length(indices)),1,1,3,:)
                x=clamp.(x.*gains.+offsets,0f0,1f0)
            end
            if flip_augmentation
                # Training-only reflection of actual camera samples. Keep RGB
                # channels/speed/drive unchanged and reverse the steer label.
                flipped=findall(rand(rng,Bool,length(indices)))
                x[:,:,:,flipped]=reverse(x[:,:,:,flipped];dims=1)
                y[1,flipped].*=-1f0
                c!==nothing && (c[:,flipped]=c[[3,2,1],flipped])
            end
            x=input_transform(x)
            size(x)==(model.image_size...,3,length(indices)) && all(isfinite,x) || error("invalid transformed camera batch")
            network_audit!==nothing && network_audit(epoch,indices,x)
            loss,grad=Flux.withgradient(m->_visual_loss(m,x,v,y,c),model)
            isfinite(loss) || error("nonfinite visual loss")
            # Check the actual CNN convolution gradient, not just a residual head.
            g=grad[1].encoder.layers[1].weight
            all(isfinite,g) || error("nonfinite CNN gradient")
            first_gradient_norm===nothing && (first_gradient_norm=sqrt(sum(abs2,g)))
            Flux.update!(opt,model,grad[1])
            total+=Float32(loss)*length(indices)
        end
        push!(losses,total/n)
    end
    cnn_weight_change=sqrt(sum(abs2,model.encoder[1].weight.-initial_cnn_weight))
    return (;losses,first_cnn_gradient_norm=first_gradient_norm,cnn_weight_change)
end
