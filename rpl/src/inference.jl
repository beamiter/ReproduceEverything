# Keep the differentiable, batched graph separate from these mutating kernels. In
# deployment, scratch space belongs to the individual controller instead.
"""Reusable Float32 activations for a single student. Use one per concurrent stream."""
struct StudentWorkspace{C}
    camera::Array{Float32,4}
    convolutions::C
    features::Matrix{Float32}
    state::Matrix{Float32}
    tokens::Matrix{Float32}
    normed::Matrix{Float32}
    reductions::Matrix{Float32}
    qkv::Matrix{Float32}
    scores::Array{Float32,3}
    mixed::Matrix{Float32}
    hidden::Matrix{Float32}
    lower_input::Matrix{Float32}
    upper_input::Matrix{Float32}
    head::NTuple{4,Matrix{Float32}}
    action::Matrix{Float32}
end

function StudentWorkspace()
    channels = (2,16,32,32)
    convolutions = ntuple(3) do i
        m,n = channels[i],channels[i+1]
        w,h = 48 >> (i-1),27 >> (i-1)
        y = zeros(Float32,w÷2,h÷2,n,1)
        col = zeros(Float32,(w÷2)*(h÷2),16m)
        (;y,col)
    end
    mat(m,n) = Matrix{Float32}(undef,m,n)
    StudentWorkspace(zeros(Float32,48,27,2,1),convolutions,mat(36,32),mat(115,5),
        mat(64,37),mat(64,37),mat(1,37),mat(192,37),zeros(Float32,37,37,4),
        mat(64,37),mat(256,37),mat(639,1),mat(575,1),
        (mat(512,1),mat(256,1),mat(256,1),mat(128,1)),mat(29,1))
end

# The two camera encoders always use a 4×4 cross-correlation, stride 2,
# padding 1. Pack each patch in width/height/channel order for mul!. Keeping
# the vertical bounds check outside the x loop avoids generic im2col setup.
function _camera_patches!(col,x)
    width,height,channels,_ = size(x)
    w,h = width ÷ 2,height ÷ 2
    size(col)==(w*h,16channels) || throw(DimensionMismatch("incorrect camera patch buffer"))
    @inbounds for c in 1:channels, dy in 1:4, dx in 1:4
        k = dx+4*(dy-1)+16*(c-1)
        for j in 1:h
            y = 2j+dy-3
            row = w*(j-1)
            if 1 <= y <= height
                for i in 1:w
                    u = 2i+dx-3
                    col[row+i,k] = 1 <= u <= width ? x[u,y,c,1] : 0f0
                end
            else
                for i in 1:w
                    col[row+i,k] = 0f0
                end
            end
        end
    end
    return col
end

function _camera_features!(ws,layers,depth,cam,gate)
    # Each channel sees the same camera at two capture times.
    input = ws.camera
    copyto!(input,1,depth,1+1296*(cam-1),1296)
    copyto!(input,1297,depth,2593+1296*(cam-1),1296)
    for i in 1:3
        (;y,col) = ws.convolutions[i]
        layer = layers[i]
        _camera_patches!(col,input)
        mul!(reshape(y,size(col,1),:),col,reshape(layer.w,size(col,2),:))
        y .+= reshape(layer.b,1,1,:,1)
        i<3 && (y .= NNlib.relu.(y))
        input = y
    end
    ws.features[18cam-17:18cam,:] .= reshape(input,18,32) .* gate
end

function _infer_dense!(dest,p,input)
    mul!(dest,p.w,input)
    dest .+= p.b
end

function _infer_norm!(ws,p)
    y,r = ws.normed,ws.reductions
    sum!(r,ws.tokens)
    y .= ws.tokens .- r ./ 64f0
    sum!(abs2,r,y)
    r .= sqrt.(r ./ 64f0 .+ 1f-5)
    y .= p.w .* (y ./ r) .+ p.b
end

function _infer_block!(ws,p)
    _infer_norm!(ws,p.norm1)
    _infer_dense!(ws.qkv,p.qkv,ws.normed)
    # Operate directly on each head's strided rows of the packed matrix.
    @views for i in 1:4
        rows = (16i-15):16i
        q = ws.qkv[rows,:]
        k = ws.qkv[rows .+ 64,:]
        mul!(ws.scores[:,:,i],transpose(k),q)
    end
    ws.scores .*= 0.25f0
    NNlib.softmax!(ws.scores;dims=1)
    @views for i in 1:4
        rows = (16i-15):16i
        v = ws.qkv[rows .+ 128,:]
        mul!(ws.mixed[rows,:],v,ws.scores[:,:,i])
    end
    _infer_dense!(ws.normed,p.out,ws.mixed)
    ws.tokens .+= ws.normed
    _infer_norm!(ws,p.norm2)
    _infer_dense!(ws.hidden,p.up,ws.normed)
    ws.hidden .= NNlib.gelu_erf.(ws.hidden)
    _infer_dense!(ws.normed,p.down,ws.hidden)
    ws.tokens .+= ws.normed
end

function _infer_head!(dest,ws,layers,x)
    for i in 1:4
        _infer_dense!(ws.head[i],layers[i],x)
        x = ws.head[i]
        x .= NNlib.elu.(x)
    end
    _infer_dense!(dest,layers[5],x)
end

"""
    student_action!(dest, workspace, student, state, depth, velocity; upper=state)

Single-frame CPU inference. Supply a 29-value destination and a
`StudentWorkspace()`. Scratch is overwritten on every call and holds
no cached parameters. Use `student_action` for batches and gradients.
"""
function student_action!(dest::AbstractVector,ws::StudentWorkspace,s::Student,
                         state::AbstractVector,depth::AbstractVector,velocity::AbstractVector;
                         upper=state)
    length(dest)==29 || throw(DimensionMismatch("expected 29 actions"))
    length(state)==length(upper)==575 && length(depth)==5184 && length(velocity)==2 ||
        throw(DimensionMismatch("expected 575 state, 5184 depth and 2 velocity values"))
    all(isfinite,state) && all(isfinite,depth) && all(isfinite,velocity) &&
        (upper === state || all(isfinite,upper)) || throw(ArgumentError("non-finite RPL inputs"))
    p = s.params
    mask = vision_mask(Float32(velocity[1]),s.threshold)
    _camera_features!(ws,p.front,depth,1,mask.front)
    _camera_features!(ws,p.back,depth,2,mask.back)
    copyto!(ws.state,state)
    @views begin
        _infer_dense!(ws.tokens[:,1:32],p.vision,ws.features)
        ws.tokens[:,1:32] .+= p.vision_pos
        _infer_dense!(ws.tokens[:,33:37],p.state,ws.state)
        ws.tokens[:,33:37] .+= p.state_pos
    end
    for block in p.blocks
        _infer_block!(ws,block)
    end
    copyto!(ws.lower_input,1,ws.tokens,64*36+1,64)
    copyto!(ws.lower_input,65,ws.state,1,575)
    copyto!(ws.upper_input,upper)
    @views _infer_head!(ws.action[1:15,:],ws,p.lower,ws.lower_input)
    @views _infer_head!(ws.action[16:29,:],ws,p.upper,ws.upper_input)
    copyto!(dest,ws.action)
end
