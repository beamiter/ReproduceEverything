# Chronological unions of closed intervals. Retain singleton contacts even
# though they contribute zero duration and zero probability.
const _ContactSpans = Vector{Tuple{_DistanceQ,_DistanceQ}}

struct _ContactSets
    inner::_ContactSpans
    outer::_ContactSpans
end
_finished(::_ContactSets) = false

function _append_span!(spans,lo,hi)
    if isempty(spans) || lo > last(spans)[2]
        push!(spans,(lo,hi))
    else
        spans[end] = (last(spans)[1],max(hi,last(spans)[2]))
    end
    return nothing
end

function _inside!(sets,lo,hi)
    _append_span!(sets.inner,lo,hi)
    _append_span!(sets.outer,lo,hi)
end

# b describes the squared distance minus squared radius, up to a positive
# scale. All basis functions are strictly positive on the open interval.
function _contact_boxes!(sets,b,lo,hi,depth)
    if maximum(b)<=0
        _inside!(sets,lo,hi)
    elseif minimum(b)>=0
        iszero(first(b)) && _inside!(sets,lo,lo)
        iszero(last(b)) && _inside!(sets,hi,hi)
    elseif depth==0
        # A mixed control polygon need not cross the boundary. Retain an
        # ambiguous box only if a contact actually occurs (including tangency).
        _first_nonpositive(b,0) === nothing && return
        _append_span!(sets.outer,lo,hi)
        first(b)<=0 && _append_span!(sets.inner,lo,lo)
        last(b)<=0 && _append_span!(sets.inner,hi,hi)
    else
        left,right = _bisect_distance(b)
        mid = (lo+hi)/2
        _contact_boxes!(sets,left,lo,mid,depth-1)
        _contact_boxes!(sets,right,mid,hi,depth-1)
    end
    return nothing
end

function _visit_span!(sets::_ContactSets,p,v,a,j,start,h,index,r2,depth)
    # Preserve an exact, potentially non-dyadic, tangent on a straight line.
    if all(iszero,a) && all(iszero,j)
        vv = sum(abs2,v)
        if !iszero(vv)
            u = clamp(-sum(p .* v)/vv,zero(h),h)
            d2 = sum(abs2,p .+ u .* v)
            if d2>=r2
                d2==r2 && _inside!(sets,start+u,start+u)
                p .+= h .* v
                return
            end
        end
    end
    b,scale = _distance_controls!(p,v,a,j,h)
    _contact_boxes!(sets,_distance_level(b,scale,r2),start,start+h,depth)
end

_span_length(spans) = sum(((hi-lo) for (lo,hi) in spans);init=zero(_DistanceQ))

struct _ContactWindows
    duration::_DistanceQ
    inner::_ContactSpans
    outer::_ContactSpans
    lower::_DistanceQ
    upper::_DistanceQ
end

"""
    contact_windows(plan, center; velocity=nothing, acceleration=nothing, radius=0, depth=56)

Enclose all contact times with the moving closed ball used by
[`closest_approach`](@ref). The sorted, disjoint closed intervals in
`inner` are guaranteed contacts. The union of `outer` contains every
contact and is empty exactly when there is no contact. A single outer
interval may enclose several encounters. Either side of a waypoint counts.

`lower` and `upper` bracket total contact time, including sustained motion
on the surface. `duration` is the plan length in seconds. Endpoints and
lengths are exact rationals. Each unresolved cell spans at most its
common jerk interval divided by 2^depth. Read the interval arrays as
immutable. Reuse a result for different [`sampling_coverage`](@ref) periods.
"""
function contact_windows(plan::AbstractVector{<:SyncResult},center::AbstractVector;
        velocity=nothing,acceleration=nothing,radius::Real=0,depth::Integer=56)
    sets = _ContactSets(_ContactSpans(),_ContactSpans())
    duration = _walk_approach!(sets,plan,center,velocity,acceleration,radius,depth)
    return _ContactWindows(duration,sets.inner,sets.outer,
                           _span_length(sets.inner),_span_length(sets.outer))
end

contact_windows(sr::SyncResult,center::AbstractVector;kwargs...) =
    contact_windows([sr],center;kwargs...)

function contact_windows(tr::TrajectoryResult,center::Real;
        velocity::Real=0,acceleration::Real=0,kwargs...)
    sr = SyncResult([tr],profile_duration(tr.profile))
    return contact_windows(sr,[center];velocity=[velocity],acceleration=[acceleration],kwargs...)
end

# Map each encounter modulo the sampling period before taking the union.
# Two separate encounters can be seen by precisely the same phases.
function _phase_union(spans,period)
    pieces = _ContactSpans()
    for (lo,hi) in spans
        width = hi-lo
        width>=period && return [(zero(period),period)]
        left = mod(lo,period)
        right = left+width
        push!(pieces,(left,min(right,period)))
        right>=period && push!(pieces,(zero(period),right-period))
    end
    merged = _ContactSpans()
    for (lo,hi) in sort!(pieces)
        _append_span!(merged,lo,hi)
    end
    return merged
end

"""
    sampling_coverage(windows, period)

For a uniform phase in `[0, period)`, bound the probability of observing
at least one contact when sampling at `phase + k*period`, k ≥ 0, within
the plan. Neither endpoint is automatically sampled. Returns exact
rational probability bounds `lower` and `upper` and their corresponding
phase intervals `inner` and `outer` in seconds. Intersect the intervals
with the half-open phase domain when testing a specific phase. Isolated
contacts have zero measure even when some phases detect them.
"""
function sampling_coverage(windows::_ContactWindows,period::Real)
    !(period isa Bool) && isfinite(period) && period>0 ||
        throw(ArgumentError("sampling period must be positive and finite"))
    dt = _DistanceQ(period isa Irrational ? Float64(period) : period)
    inner = _phase_union(windows.inner,dt)
    outer = _phase_union(windows.outer,dt)
    return (;lower=_span_length(inner)/dt,upper=_span_length(outer)/dt,inner,outer)
end
