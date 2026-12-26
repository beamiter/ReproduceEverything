# The forward pass retains layer inputs, not the much larger patch matrices.
# Reconstruct patches one band at a time in the reverse pass.
function conv_back!(grad, p, x, name, bn, stride, dy; need_input=true)
    scale = p.w[bn*".weight"] ./ sqrt.(p.w[bn*".running_var"] .+ 1f-5)
    d,ow,oh = size(dy)
    c,w,h = size(x)
    weight = p.w[name*".weight"]::Matrix{Float32}
    k = isqrt(size(weight,1)÷c)
    pad = k÷2
    delta = reshape(dy .* scale, d,:)
    dw = zeros(Float32,size(weight))
    dx = zeros(Float32,size(x))
    band = max(1,min(oh,1500000÷(k*k*c*ow)))
    col = Matrix{Float32}(undef,k*k*c,ow*band)
    for y0 in 1:band:oh
        y1 = min(oh, y0+band-1)
        patches = view(col,:,1:(y1-y0+1)*ow)
        g = view(delta,:,(y0-1)*ow+1:y1*ow)
        im2col!(col,x,k,stride,y0,y1)
        mul!(dw,patches,g',1f0,1f0)
        need_input || continue
        mul!(patches,weight,g)
        @inbounds for j in y0:y1, i in 1:ow
            top, left = (j-1)*stride+1-pad, (i-1)*stride+1-pad
            offset = ((j-y0)*ow+i-1)*k*k*c
            a, b = max(1,left), min(w,left+k-1)
            for y in max(1,top):min(h,top+k-1)
                dst = ((y-1)*w+a-1)*c
                src = offset + ((y-top)*k+a-left)*c
                @simd for n in 1:(b-a+1)*c
                    dx[dst+n] += col[src+n]
                end
            end
        end
    end
    grad[name*".weight"] = dw
    dx
end

function unpool(x,dy)
    c,w,h = size(x)
    dx = zeros(Float32,size(x))
    @inbounds for j in axes(dy,3), i in axes(dy,2), ch in 1:c
        best, index = 0f0, 0
        for y in max(1,2j-2):min(h,2j), a in max(1,2i-2):min(w,2i)
            if x[ch,a,y] > best
                best, index = x[ch,a,y], ((y-1)*w+a-1)*c+ch
            end
        end
        index != 0 && (dx[index] += dy[ch,i,j])
    end
    dx
end

function residual_block!(tape, grad, p, x, s, stride)
    a = convbn(p,x,s*"conv1",s*"bn1",stride)
    a .= max.(0f0,a)
    y = convbn(p,a,s*"conv2",s*"bn2")
    shortcut = stride == 1 ? x : convbn(p,x,s*"downsample.0",s*"downsample.1",stride)
    y .= max.(0f0,y .+ shortcut)
    function back(dy)
        dy .*= y .> 0
        da = conv_back!(grad,p,a,s*"conv2",s*"bn2",1,dy)
        da .*= a .> 0
        dx = conv_back!(grad,p,x,s*"conv1",s*"bn1",stride,da)
        dx .+= stride == 1 ? dy : conv_back!(grad,p,x,s*"downsample.0",s*"downsample.1",stride,dy)
        dx
    end
    push!(tape,back)
    y
end

function record_backbone(p, grad, rgb)
    size(rgb)==(3,640,480) && eltype(rgb)==UInt8 || throw(DimensionMismatch("Expected 3×640×480 RGB bytes"))
    image = normalize_input(p,"observation.images.top",rgb ./ 255f0)
    stem = convbn(p,image,"backbone.conv1","backbone.bn1",2)
    stem .= max.(0f0,stem)
    x = pool(stem)
    tape = Function[]
    for i in 1:4, j in 0:1
        x = residual_block!(tape,grad,p,x,"backbone.layer$i.$j.",i>1 && j==0 ? 2 : 1)
    end
    function back(dx)
        g = reshape(dx,512,20,15)
        for f in Iterators.reverse(tape)
            g = f(g)
        end
        conv_back!(grad,p,image,"backbone.conv1","backbone.bn1",2,unpool(stem,g);need_input=false)
        nothing
    end
    reshape(x,512,:), back
end
