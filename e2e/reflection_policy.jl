import .JuliaFunE2E: visual_actions

"""Explicit reflection projection; the original single-frame policy stays unchanged.

This is a research constraint, not a claim that reflected CARLA scenes are physical
equivalents. The control uses two identical forward passes to match CNN exposure.
"""
struct ReflectionDrivingPolicy{M}
    base::M
    projected::Bool
end
Flux.@layer ReflectionDrivingPolicy trainable=(base,)

mirror_navigation(c::Nothing) = nothing
function mirror_navigation(c::AbstractMatrix)
    size(c,1)==3 || throw(DimensionMismatch("left/straight/right navigation required"))
    c[[3,2,1],:]
end

function visual_actions(m::ReflectionDrivingPolicy,x::AbstractArray,v::AbstractArray,c=nothing)
    ndims(x)==4 && size(x)[1:3]==(64,40,3) || throw(DimensionMismatch("64x40 RGB batch required"))
    length(v)==size(x,4) || throw(DimensionMismatch("speed batch mismatch"))
    c===nothing || size(c)==(3,size(x,4)) || throw(DimensionMismatch("navigation batch mismatch"))
    a=visual_actions(m.base,x,v,c)
    if m.projected
        b=visual_actions(m.base,reverse(x;dims=1),v,mirror_navigation(c))
        return vcat((a[1:1,:].-b[1:1,:])./2f0,(a[2:2,:].+b[2:2,:])./2f0)
    end
    # Matched two-view compute/exposure; no extra independent training examples.
    b=visual_actions(m.base,x,v,c)
    (a.+b)./2f0
end

function reflection_loss(m,x,v,y,c=nothing)
    mean(abs2,reshape(Float32[1,.2],2,1).*(visual_actions(m,x,v,c).-y))
end
