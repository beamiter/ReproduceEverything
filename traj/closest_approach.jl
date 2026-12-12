include("bernstein_distance.jl")

mutable struct _ApproachBounds
    lower::_DistanceQ
    upper::_DistanceQ
    time::_DistanceQ
    segment::Int
    contact::Union{Nothing,Tuple{_DistanceQ,_DistanceQ,Int}}
end

function _retain_approach!(result,lower,upper,t,index)
    if result.segment==0 || upper<result.upper
        result.upper = upper
        result.time = t
        result.segment = index
    end
    result.lower = min(result.lower,lower)
end

# The linear case has an exact rational minimizer. A crossing, if one
# exists, occurs on the decreasing branch before that minimizer.
function _linear_approach!(result,p,v,start,h,index,r2,depth)
    pp = sum(abs2,p)
    vv = sum(abs2,v)
    pv = sum(p .* v)
    u = iszero(vv) ? zero(h) : clamp(-pv/vv,zero(h),h)
    squared(t) = pp + t*(2pv + vv*t)
    d2 = squared(u)
    _retain_approach!(result,d2,d2,start+u,index)
    if result.contact===nothing && d2<=r2
        lo,hi = zero(h),u
        if pp<=r2
            hi = zero(h)
        elseif d2==r2
            lo = u
        else
            for _ in 1:depth
                mid = (lo+hi)/2
                d = squared(mid)
                if d==r2
                    lo = hi = mid
                    break
                elseif d>r2
                    lo = mid
                else
                    hi = mid
                end
            end
        end
        result.contact = (start+lo,start+hi,index)
    end
    for i in eachindex(p)
        p[i] += h*v[i]
    end
end

function _approach_span!(result,b,scale,start,h,index,r2,depth)
    # Spans are visited in time order. This one cannot improve either
    # the best distance or the earliest known contact.
    if result.segment>0 && minimum(b)>=result.upper*scale
        return
    end
    low,high,k = _minimum_distance_box(b,depth)
    denominator6 = scale << (6depth)
    lower,upper = low//denominator6,high//denominator6
    tick = h / (one(BigInt)<<depth)
    time = start+tick*k

    if result.contact===nothing && lower<=r2
        hit = _first_nonpositive(_distance_level(b,scale,r2),depth)
        if hit !== nothing
            result.contact = (start+tick*hit[1],start+tick*hit[2],index)
        end
    end
    # Keep the distance and nearest-time estimates independent of the
    # caller's radius. Check for exact zeros even between dyadic samples.
    if iszero(low)
        zero_hit = _first_nonpositive(b,depth)
        if zero_hit !== nothing
            _retain_approach!(result,lower,lower,start+tick*(zero_hit[1]+zero_hit[2])/2,index)
            return
        end
    end
    lower,upper = _tight_distance_bounds(b,scale,lower,upper)
    _retain_approach!(result,lower,upper,time,index)
end

function _approach_segment!(result,sr,index,origin,center,velocity,acceleration,r2,depth)
    Q = _DistanceQ
    axes = sr.trajectories
    n = length(axes)
    ts,js = cut_segments_to_time([tr.profile.times for tr in axes],
                                  [tr.profile.jerks for tr in axes],fill(sr.duration,n))
    remaining = [Q.(durations) for durations in ts]
    # A short final phase can disappear from an ordinary floating sum.
    # Retain all commands selected by cut_segments_to_time and extend
    # shorter axes with zero jerk until the last retained command ends.
    finish = max(Q(sr.duration),maximum(sum,remaining))
    phase = ones(Int,n)
    p,v,a,j = (Vector{Q}(undef,n) for _ in 1:4)
    for i in 1:n
        s = first(axes[i].knots)
        p[i] = Q(s.p)-center[i]-origin*(velocity[i]+acceleration[i]*origin/2)
        v[i] = Q(s.v)-velocity[i]-acceleration[i]*origin
        a[i] = Q(s.a)-acceleration[i]
    end
    t = zero(Q)
    while true
        h = finish-t
        for i in 1:n
            row = remaining[i]
            while phase[i]<=length(row) && iszero(row[phase[i]])
                phase[i]+=1
            end
            if phase[i]<=length(row)
                h = min(h,row[phase[i]])
                j[i] = Q(js[i][phase[i]])
            else
                j[i] = 0
            end
        end
        if iszero(h) || (all(iszero,a) && all(iszero,j))
            _linear_approach!(result,p,v,origin+t,h,index,r2,depth)
        else
            b,scale = _distance_controls!(p,v,a,j,h)
            _approach_span!(result,b,scale,origin+t,h,index,r2,depth)
        end
        t+=h
        (t==finish || iszero(result.upper)) && break
        for i in 1:n
            phase[i] <= length(remaining[i]) && (remaining[i][phase[i]] -= h)
        end
    end
    return origin+finish
end

function _coordinate_vector(x,n,label)
    x===nothing && return zeros(_DistanceQ,n)
    x isa AbstractVector && length(x)==n ||
        throw(DimensionMismatch("need one $label per axis"))
    all(s -> s isa Real && !(s isa Bool) && isfinite(s),x) ||
        throw(ArgumentError("$label must contain finite real numbers"))
    return _DistanceQ[s isa Irrational ? Float64(s) : s for s in x]
end

"""
    closest_approach(plan, center; velocity=nothing, acceleration=nothing,
                     radius=0, depth=56)

Bound the continuous minimum Euclidean distance between a jerk-limited
plan and a moving center. Center coordinates are given at time zero.
The center follows a constant-acceleration law. Its initial velocity and
acceleration default to zero.
A nonnegative radius describes a closed ball, so tangencies count.

Return `lower_bound` and `distance` (an upper bound), the estimated
nearest `time` and `segment`, `intersects`, and `first_contact`. The last
field is `nothing` or a time bracket `(lower,upper,segment)`. A reported
nearest time is an estimate, not the entry time. Bounds round outward to
Float64, with at most one representable step between them. Depth controls
time refinement. Distance bounds and intersection decisions use exact
arithmetic even at depth zero.

The calculation follows the supplied initial states and jerk commands.
It retains all phases at a rounded profile endpoint, extends shorter axes
with zero jerk, and restarts from each segment's own initial state.
"""
function closest_approach(plan::AbstractVector{<:SyncResult},center::AbstractVector;
        velocity=nothing,acceleration=nothing,radius::Real=0,depth::Integer=56)
    n,_ = _plan_dimensions(plan)
    !(radius isa Bool) && isfinite(radius) && radius>=0 ||
        throw(ArgumentError("radius must be finite and nonnegative"))
    !(depth isa Bool) && 0<=depth<=1024 ||
        throw(ArgumentError("depth must be an integer between 0 and 1024"))
    c = _coordinate_vector(center,n,"center coordinate")
    v = _coordinate_vector(velocity,n,"velocity")
    a = _coordinate_vector(acceleration,n,"acceleration")
    r2 = _DistanceQ(radius isa Irrational ? Float64(radius) : radius)^2
    state = _ApproachBounds(1//0,1//0,0,0,nothing)
    t = zero(_DistanceQ)
    for (index,segment) in enumerate(plan)
        t = _approach_segment!(state,segment,index,t,c,v,a,r2,Int(depth))
        iszero(state.upper) && break
    end
    entry = state.contact
    first_contact = entry===nothing ? nothing :
        (lower=_distance_round(entry[1]^2,false),upper=_distance_round(entry[2]^2,true),
         segment=entry[3])
    return (distance=_distance_round(state.upper,true),
            lower_bound=_distance_round(state.lower,false),time=Float64(state.time),
            segment=state.segment,intersects=entry!==nothing,first_contact)
end

closest_approach(sr::SyncResult,center::AbstractVector;kwargs...) =
    closest_approach([sr],center;kwargs...)

function closest_approach(tr::TrajectoryResult,center::Real;
        velocity::Real=0,acceleration::Real=0,kwargs...)
    sr = SyncResult([tr],profile_duration(tr.profile))
    return closest_approach(sr,[center];velocity=[velocity],acceleration=[acceleration],kwargs...)
end
