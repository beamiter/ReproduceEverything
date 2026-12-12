# A candidate for the largest signed displacement over a fixed horizon.
# Follow the highest allowable acceleration, then the line λ+K*t, then
# the lowest acceleration that can still reach the prescribed final a.
# Increasing λ raises the acceleration pointwise, hence the final speed.
function _free_boundary(m, duration)
    (;v0,vf,a0,af,vmax,A,L,J,K) = m
    t = Float64(duration)
    fixed = !isnan(af)
    if fixed
        L <= af <= A && a0+K*t <= af <= a0+J*t || return nothing
    end
    function switches(λ)
        until = clamp(max((λ-a0)/(J-K),(λ-A)/(-K)),0.,t)
        top = min(until,(A-a0)/J)
        fall = min(t,(λ-L)/(-K))
        if fixed
            fall = min(fall,(λ-af+J*t)/(J-K))
        end
        fall = max(until,fall)
        rise = fixed ? max(fall,t-(af-L)/J) : t
        return (top,until-top,fall-until,rise-fall,t-rise)
    end
    bumps = (J,0.,K,0.,J)
    function speed(λ)
        v,a = v0,a0
        for (h,j) in zip(switches(λ),bumps)
            v += (a+j*h/2)*h
            a += j*h
        end
        return v
    end
    lo = a0
    hi = (fixed ? af : min(A,a0+J*t))-K*t
    isfinite(hi) && hi>=lo || return nothing
    # A trajectory can touch vmax before the endpoint. Join the fastest
    # approach to a zero-acceleration coast and the necessary terminal ramp.
    if L<=0<=A
        before = _ramp_to_speed(v0,a0,vmax,A,J,K)
        if before!==nothing
            tail = if isfinite(vf)
                _pv_tail(vmax,vf,L,K)
            elseif !fixed || af<=0
                (fixed ? af/K : 0.,0.,0.)
            else
                after = _ramp_to_speed(vmax,-af,vmax,-L,J,K)
                after===nothing ? nothing : reverse(first(after))
            end
            if tail!==nothing
                coast = t-sum(first(before))-sum(tail)
                if coast>=0 && all(>=(0),first(before)) && all(>=(0),tail)
                    return (first(before)...,coast,tail...),(J,0.,K,0.,K,0.,J)
                end
            end
        end
    end
    target = isfinite(vf) ? vf : vmax
    upper, lower = speed(hi), speed(lo)
    if isfinite(vf)
        # A prescribed speed must lie in the acceleration envelope. This
        # also catches a duration just short of a saturated single ramp.
        tolerance = 64eps(Float64)*max(abs(v0),abs(target),abs(upper),abs(lower))
        lower-tolerance <= target <= upper+tolerance || return nothing
    end
    upper <= target && return switches(hi),bumps
    lower <= target + 1e-9 || return nothing
    # Reach the requested speed or the speed limit without a coast.
    while true
        mid = lo+(hi-lo)/2
        lo < mid < hi || break
        if speed(mid)>target
            hi=mid
        else
            lo=mid
        end
    end
    if isfinite(vf) && abs(speed(hi)-vf) < abs(speed(lo)-vf)
        return switches(hi),bumps
    end
    return switches(lo),bumps
end

function _boundary_profile(s::PVA{T},g,lim,duration,pol) where T
    motion = _oriented_motion(s,g,lim,pol)
    phases = _free_boundary(motion,duration)
    phases === nothing && return nothing
    times,jerks = phases
    all(x -> isfinite(x) && x>=0, times) || return nothing
    tt,jj = simplify_segments(T[dt for dt in times],T[pol*j for j in jerks]; t_tol=0)
    pr = Profile(tt,jj)
    tr = TrajectoryResult(pr,integrate_profile(s,pr),0,pol,true)
    return _solver_limits(tr,lim) ? tr : nothing
end

function _free_target_ok(tr,g,lim,duration)
    return abs(profile_duration(tr.profile)-duration) <= 1e-6*duration &&
           _command_reaches(tr,g,lim) && _solver_limits(tr,lim)
end

# A convex combination of commands at equal duration gives the same
# combination of the resulting PVA states for each t, including at the end.
function _mix_profiles(a::Profile{T},b::Profile{T},fraction,lim) where T
    i=j=1
    left,right=a.times[1],b.times[1]
    times,jerks=T[],T[]
    while i<=length(a.times) && j<=length(b.times)
        h=min(left,right)
        if h>0
            u,v=a.jerks[i],b.jerks[j]
            push!(times,h)
            push!(jerks,clamp((1-fraction)*u+fraction*v,lim.j_min,lim.j_max))
        end
        left-=h
        right-=h
        if iszero(left)
            i+=1
            i<=length(a.times) && (left=a.times[i])
        end
        if iszero(right)
            j+=1
            j<=length(b.times) && (right=b.times[j])
        end
    end
    return Profile(simplify_segments(times,jerks;t_tol=0)...)
end

function _timed_free(s::PVA{T}, g::PVA{T}, lim::Limits{T}, duration::T) where T
    T in (Float32,Float64) && duration>0 && (isnan(g.v) || isnan(g.a)) || return nothing
    lim.v_min <= s.v <= lim.v_max && lim.a_min <= s.a <= lim.a_max || return nothing
    box = finite_jerk_limits(lim)
    isfinite(g.v) && _pv_excursion(s,box,duration) && return nothing
    hi = _boundary_profile(s,g,box,duration,1)
    lo = _boundary_profile(s,g,box,duration,-1)
    if lo!==nothing && hi!==nothing
        delta = hi.knots[end].p-lo.knots[end].p
        if delta>0
            fraction = (g.p-lo.knots[end].p)/delta
            if 0<fraction<1
                pr = _mix_profiles(lo.profile,hi.profile,fraction,box)
                tr = TrajectoryResult(pr,integrate_profile(s,pr),0,1,true)
                _free_target_ok(tr,g,box,duration) && return tr
            end
        end
    end
    for tr in (hi,lo)
        tr!==nothing && _free_target_ok(tr,g,box,duration) && return tr
    end
    return nothing
end

# Never stretch an initial recovery. Only the verified in-bounds portion
# may be replaced by a longer interpolation at the requested endpoint.
function _retime_free_suffix(base,g,lim,duration)
    recovery = _validated_recovery(base,lim)
    recovery === nothing && return nothing
    (;prefix,recovered) = recovery
    remaining = duration - profile_duration(prefix)
    remaining > 0 || return nothing
    start = first(base.knots)
    anchor = _pv_recovery_start(start,prefix,recovered,lim)
    suffix = _timed_free(anchor,g,lim,remaining)
    suffix === nothing && return nothing
    initial = TrajectoryResult(prefix,integrate_profile(start,prefix),0,base.polarity,true)
    result = _concat_results(start,initial,suffix)
    abs(profile_duration(result.profile)-duration) <= 1e-6*duration &&
        _command_reaches(result,g,lim) && _base_limits(result,lim) || return nothing
    return result
end
