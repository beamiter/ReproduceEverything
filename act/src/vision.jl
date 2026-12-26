# ResNet-18. Images are C × W × H so each receptive field row is contiguous.
# Construct columns one band at a time to keep the temporary buffer small.
function conv(x::Array{Float32,3}, weight::Matrix{Float32}, stride::Int)
    c,w,h = size(x)
    k = isqrt(size(weight,1) ÷ c)
    size(weight,1) == k*k*c && isodd(k) || error("Incompatible convolution")
    d = size(weight,2)
    if k == 1 && stride == 1
        return reshape(weight' * reshape(x,c,:), d,w,h)
    end
    ow,oh = cld(w,stride),cld(h,stride)
    out = Matrix{Float32}(undef,d,ow*oh)
    band = max(1,min(oh, 1500000 ÷ (k*k*c*ow)))
    col = Matrix{Float32}(undef,k*k*c,ow*band)
    @inbounds for y0 in 1:band:oh
        y1 = min(oh, y0+band-1)
        n = (y1-y0+1)*ow
        im2col!(col,x,k,stride,y0,y1)
        mul!(view(out,:,(y0-1)*ow+1:y1*ow),weight',view(col,:,1:n))
    end
    reshape(out,d,ow,oh)
end

function convbn(p, x, block, bn, stride=1)
    w = p.w
    a = conv(x, w[block*".weight"], stride)
    scale = w[bn*".weight"] ./ sqrt.(w[bn*".running_var"] .+ 1f-5)
    bias = w[bn*".bias"] .- w[bn*".running_mean"] .* scale
    a .= a .* scale .+ bias
end

function pool(x)
    c,w,h = size(x)
    out = zeros(Float32,c,cld(w,2),cld(h,2))
    # Input is post-ReLU. Zero padding thus gives the same maxima as -Inf.
    @inbounds for j in axes(out,3), i in axes(out,2)
        for y in max(1,2j-2):min(h,2j), a in max(1,2i-2):min(w,2i)
            @simd for k in 1:c
                out[k,i,j] = max(out[k,i,j], x[k,a,y])
            end
        end
    end
    out
end

function vision(p::Policy, rgb::AbstractArray{UInt8,3})
    size(rgb) == (3,640,480) || throw(DimensionMismatch("Expected 3×640×480 RGB"))
    x = normalize_input(p,"observation.images.top",rgb ./ 255f0)
    x = convbn(p,x,"backbone.conv1","backbone.bn1",2)
    x .= max.(0f0,x)
    x = pool(x)
    for stage in 1:4, block in 0:1
        s = "backbone.layer$stage.$block."
        stride = stage > 1 && block == 0 ? 2 : 1
        a = convbn(p,x,s*"conv1",s*"bn1",stride)
        a .= max.(0f0,a)
        a = convbn(p,a,s*"conv2",s*"bn2")
        shortcut = stride == 1 ? x : convbn(p,x,s*"downsample.0",s*"downsample.1",stride)
        a .= max.(0f0,a .+ shortcut)
        x = a
    end
    dense(p, "encoder_img_feat_input_proj", reshape(x,512,:))
end


function im2col!(col,x,k,stride,y0,y1)
    c,w,h = size(x)
    ow = cld(w,stride)
    pad = k ÷ 2
    @inbounds for j in y0:y1, i in 1:ow
        top, left = (j-1)*stride+1-pad, (i-1)*stride+1-pad
        offset = ((j-y0)*ow+i-1)*k*k*c
        if top < 1 || top+k-1 > h || left < 1 || left+k-1 > w
            fill!(view(col,:, (j-y0)*ow+i),0f0)
        end
        a, b = max(1,left), min(w,left+k-1)
        for y in max(1,top):min(h,top+k-1)
            src = ((y-1)*w+a-1)*c
            dst = offset + ((y-top)*k+a-left)*c
            copyto!(col,dst+1,x,src+1,(b-a+1)*c)
        end
    end
    col
end
