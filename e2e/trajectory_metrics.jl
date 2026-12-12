# CPU metrics. Preserve Float32 outputs for ordinary model tensors, but
# accumulate in at least Float64. Integers are differenced before rounding.
function _xy_samples(x, label)
    ndims(x) in (2,3) && size(x,1) == 2 && eltype(x) <: Real ||
        throw(ArgumentError("$label must be a real [2, time] or [2, time, batch] array"))
    Base.require_one_based_indexing(x)
    return ndims(x) == 2 ? reshape(x, 2, size(x,2), 1) : x
end

function _traj_pair(pred,target)
    pred = _xy_samples(pred,"pred")
    target = _xy_samples(target,"target")
    size(pred) == size(target) || throw(DimensionMismatch("trajectory sizes must match"))
    return pred,target
end

function _metric_mask(valid, steps, batch)
    valid === nothing && return nothing
    if valid isa AbstractVector && batch==1
        valid = reshape(valid,:,1)
    end
    valid isa AbstractMatrix && size(valid) == (steps,batch) ||
        throw(DimensionMismatch("valid must have shape [time,batch]"))
    Base.require_one_based_indexing(valid)
    all(x -> x isa Real && (x==0 || x==1), valid) ||
        throw(ArgumentError("valid must contain only Bool or 0/1"))
    mask = valid isa AbstractMatrix{Bool} ? valid : Bool.(valid)
    all(any(mask;dims=1)) || throw(ArgumentError("each trajectory needs at least one valid frame"))
    return mask
end

_metric_type(x) = promote_type(Float32, float(eltype(x)))
_delta(::Type{R}, x, y) where {R} = R(x)-R(y)
function _delta(::Type{R}, x::Integer, y::Integer) where {R}
    if isbitstype(typeof(x)) && isbitstype(typeof(y)) && sizeof(x) <= 8 && sizeof(y) <= 8
        return R(Int128(x)-Int128(y))
    end
    return R(BigInt(x)-BigInt(y))
end

_valid_at(mask,t,b) = mask===nothing || mask[t,b]
_xy_delta(R,x,i,y,j,b) = (_delta(R,x[1,i,b],y[1,j,b]),_delta(R,x[2,i,b],y[2,j,b]))

"""
    trajectory_metrics(traj; valid=nothing)

Path length, displacement and peak absolute coordinates per sample. Input
is [2,time] or [2,time,batch]. With a [time,batch] mask, successive valid
positions are joined directly. `n` is the input time dimension.
"""
function trajectory_metrics(traj::AbstractArray; valid=nothing)
    x = _xy_samples(traj,"traj")
    steps,batch = size(x,2),size(x,3)
    mask = _metric_mask(valid,steps,batch)
    T = _metric_type(x)
    R = promote_type(T,Float64)
    path,displacement,peak_x,peak_y = (zeros(T,batch) for _ in 1:4)
    for b in 1:batch
        start = previous = 0
        total = px = py = zero(R)
        for t in 1:steps
            _valid_at(mask,t,b) || continue
            px = max(px,abs(R(x[1,t,b])))
            py = max(py,abs(R(x[2,t,b])))
            if previous>0
                total += hypot(_xy_delta(R,x,t,x,previous,b)...)
            else
                start = t
            end
            previous = t
        end
        if start>0
            displacement[b] = hypot(_xy_delta(R,x,previous,x,start,b)...)
        end
        path[b],peak_x[b],peak_y[b] = total,px,py
    end
    return (n=steps,path_length=path,displacement=displacement,peak_abs_x=peak_x,peak_abs_y=peak_y)
end

"""Path length over consecutive valid xy positions, one value per sample."""
trajectory_path_length(traj::AbstractArray; valid=nothing) =
    trajectory_metrics(traj; valid).path_length

# A stationary segment carries the previous tangent. Leading stationary
# positions use the first observed direction, or +x for a complete stop.
function _tangent(R, target, t, previous, b)
    dx,dy = _xy_delta(R,target,t,target,previous,b)
    h = hypot(dx,dy)
    h < 1e-8 && return nothing
    if isinf(h) && isfinite(dx) && isfinite(dy)
        scale = max(abs(dx),abs(dy))
        dx,dy = dx/scale,dy/scale
        h = hypot(dx,dy)
    end
    return dx/h,dy/h
end

function _first_tangent(R,target,mask,b)
    previous = 0
    for t in axes(target,2)
        _valid_at(mask,t,b) || continue
        if previous>0
            direction = _tangent(R,target,t,previous,b)
            direction === nothing || return direction
        end
        previous = t
    end
    return one(R),zero(R)
end

function _sample_errors(R,pred,target,mask,b,track)
    ux,uy = track ? _first_tangent(R,target,mask,b) : (one(R),zero(R))
    n = previous = 0
    ade = fde = along = cross = zero(R)
    for t in axes(target,2)
        _valid_at(mask,t,b) || continue
        dx,dy = _xy_delta(R,pred,t,target,t,b)
        fde = hypot(dx,dy)
        ade += fde
        if track
            if previous>0
                direction = _tangent(R,target,t,previous,b)
                direction === nothing || ((ux,uy) = direction)
            end
            along += abs(dx*ux + dy*uy)
            cross += abs(dy*ux - dx*uy)
        end
        previous = t
        n += 1
    end
    # A mean can be finite even when a difference or the running sum
    # exceeds Float64. The exceptional path also propagates true NaN/Inf.
    if R !== BigFloat && !all(isfinite,(ade,along,cross))
        return R.(_sample_errors(BigFloat,pred,target,mask,b,track))
    end
    divisor = max(1,n)
    return ade/divisor,fde,along/divisor,cross/divisor
end

function _last_error(R,pred,target,mask,b)
    for t in reverse(axes(target,2))
        if _valid_at(mask,t,b)
            return hypot(_xy_delta(R,pred,t,target,t,b)...)
        end
    end
    return zero(R)
end

"""
    trajectory_errors(pred, target; valid=nothing)

Per-example `ade`, `fde`, `along` and `cross` errors for xy predictions.
Only valid frames contribute. The final error uses the last valid position.
Absolute along/cross errors use the direction from the previous valid target.
A leading stop uses the first nonzero tangent. For a fully stationary target
the direction is +x. An explicit mask must retain at least one frame per item.
"""
function trajectory_errors(pred::AbstractArray,target::AbstractArray; valid=nothing)
    p,y = _traj_pair(pred,target)
    steps,batch = size(p,2),size(p,3)
    mask = _metric_mask(valid,steps,batch)
    T = promote_type(_metric_type(p),_metric_type(y))
    R = promote_type(T,Float64)
    ade,fde,along,cross = (zeros(T,batch) for _ in 1:4)
    for b in 1:batch
        ade[b],fde[b],along[b],cross[b] = _sample_errors(R,p,y,mask,b,true)
    end
    return (;ade,fde,along,cross)
end

function _distances(pred,target,valid,metric)
    p,y = _traj_pair(pred,target)
    steps,batch = size(p,2),size(p,3)
    mask = _metric_mask(valid,steps,batch)
    T = promote_type(_metric_type(p),_metric_type(y))
    R = promote_type(T,Float64)
    errors = zeros(R,batch)
    for b in 1:batch
        errors[b] = metric===:fde ? _last_error(R,p,y,mask,b) :
                    first(_sample_errors(R,p,y,mask,b,false))
    end
    return errors,T
end

"""Mean xy distance over valid frames, per sample."""
function average_displacement_error(pred::AbstractArray,target::AbstractArray; valid=nothing)
    errors,T = _distances(pred,target,valid,:ade)
    return convert(Vector{T},errors)
end

"""Euclidean error at the last valid frame of each sample."""
function final_displacement_error(pred::AbstractArray,target::AbstractArray; valid=nothing)
    errors,T = _distances(pred,target,valid,:fde)
    return convert(Vector{T},errors)
end

"""Mean absolute projection on the target tangent. See [`trajectory_errors`](@ref)."""
along_track_error(pred::AbstractArray,target::AbstractArray; valid=nothing) =
    trajectory_errors(pred,target;valid).along

"""Mean absolute projection on the target normal. See [`trajectory_errors`](@ref)."""
cross_track_error(pred::AbstractArray,target::AbstractArray; valid=nothing) =
    trajectory_errors(pred,target;valid).cross

function _miss_threshold(threshold,metric)
    !(threshold isa Bool) && isfinite(threshold) && threshold>=0 ||
        throw(ArgumentError("threshold must be finite and nonnegative"))
    metric in (:fde,:ade) || throw(ArgumentError("metric must be :fde or :ade"))
end

"""
    miss_rate(pred, target; threshold=2, metric=:fde, valid=nothing)

Fraction of samples whose selected displacement error exceeds the threshold.
Compare before narrowing to the output precision. Non-finite errors count as
misses. Equality with the threshold counts as a hit.
"""
function miss_rate(pred::AbstractArray,target::AbstractArray; threshold::Real=2,
                   metric::Symbol=:fde,valid=nothing)
    _miss_threshold(threshold,metric)
    errors,_ = _distances(pred,target,valid,metric)
    isempty(errors) && return 0f0
    return Float32(count(x -> !(x <= threshold),errors)/length(errors))
end

"""
    multimodal_trajectory_metrics(pred, target; valid=nothing, threshold=2, metric=:fde)

Evaluate xy candidates [2,time,modes,batch] against [2,time,batch]. A
single sample may omit the batch axis. Columns of `ade` and `fde` enumerate
the candidates of each example. The two minima are selected independently
over whole trajectories. `ade_at_min_fde` uses the FDE winner throughout.

A mode with non-finite error on a valid frame cannot win. Ties select the
first mode. With no eligible mode, indices are zero, errors are Inf and the
sample is a miss. The mask and threshold conventions follow [`miss_rate`](@ref).
"""
function multimodal_trajectory_metrics(pred::AbstractArray,target::AbstractArray;
                                       valid=nothing,threshold::Real=2,metric::Symbol=:fde)
    _miss_threshold(threshold,metric)
    ndims(pred) in (3,4) && size(pred,1)==2 && eltype(pred)<:Real ||
        throw(ArgumentError("pred must have shape [2,time,modes,batch]"))
    Base.require_one_based_indexing(pred)
    steps,modes,batch = size(pred,2),size(pred,3),size(pred,4)
    min(steps,modes,batch)>0 || throw(ArgumentError("need frames, modes and examples"))
    x = ndims(pred)==3 ? reshape(pred,2,steps,modes,1) : pred
    y = _xy_samples(target,"target")
    size(y)==(2,steps,batch) || throw(DimensionMismatch("target time or batch size mismatch"))
    mask = _metric_mask(valid,steps,batch)
    R = promote_type(Float64,_metric_type(x),_metric_type(y))
    ade,fde = (fill(R(Inf),modes,batch) for _ in 1:2)
    min_ade,min_fde,ade_at_min_fde = (fill(R(Inf),batch) for _ in 1:3)
    ade_mode,fde_mode = zeros(Int,batch),zeros(Int,batch)
    for k in 1:modes
        mode = @view x[:,:,k,:]
        for b in 1:batch
            average,final = _sample_errors(R,mode,y,mask,b,false)
            isfinite(average) && isfinite(final) || continue
            ade[k,b],fde[k,b] = average,final
            if average < min_ade[b]
                min_ade[b],ade_mode[b] = average,k
            end
            if final < min_fde[b]
                min_fde[b],fde_mode[b],ade_at_min_fde[b] = final,k,average
            end
        end
    end
    misses = (metric===:fde ? min_fde : min_ade) .> threshold
    return (;ade,fde,min_ade,min_fde,ade_mode,fde_mode,ade_at_min_fde,
            misses,miss_rate=count(misses)/batch)
end
