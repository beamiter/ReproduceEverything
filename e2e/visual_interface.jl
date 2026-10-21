# Simulator-independent policy boundary; only RGB and measured speed.
"""Policy boundary: camera pixels and measured scalar speed, no simulator truth."""
struct VisualObservation{A<:AbstractArray}
    image::A
    speed::Float32
end

function visual_observation(image::AbstractArray,speed::Real)
    ndims(image)==3 && size(image,3)==3 || throw(DimensionMismatch("RGB image required"))
    all(x->isfinite(x)&&0<=x<=1,image) || throw(ArgumentError("image must be finite in [0,1]"))
    isfinite(speed) && 0<=speed<=15 || throw(ArgumentError("invalid measured speed"))
    VisualObservation(image,Float32(speed))
end

"Portable row-major RGB PPM output for actual camera frames."
function write_rgb_ppm(path,image)
    W,H,C=size(image)
    C==3 || throw(DimensionMismatch("RGB required"))
    open(path,"w") do io
        write(io,"P6\n$W $H\n255\n")
        for y in 1:H,x in 1:W,c in 1:3
            write(io,round(UInt8,255clamp(image[x,y,c],0f0,1f0)))
        end
    end
    path
end
