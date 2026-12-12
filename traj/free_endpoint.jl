# A positive terminal acceleration can bind the upper speed face only,
# and a negative one the lower face. Include that fixed endpoint without
# searching over a grid of guessed final speeds.
function _velocity_face(best,s,g,lim,af,polarities)
    goal = PVA(g.p,af>0 ? lim.v_max : lim.v_min,af)
    root,first = _moving_extrema(s,goal,lim,polarities)
    if !first
        cap = _bounded_extremum(s,goal,lim,1:8,polarities)
        if cap!==nothing && (root===nothing || profile_duration(cap.profile)<profile_duration(root.profile))
            root = cap
        end
    end
    if root !== nothing && _command_reaches(root,goal,lim) &&
       (best === nothing || profile_duration(root.profile) < profile_duration(best.profile))
        return root
    end
    return best
end

# The analytical candidates below use signed local coordinates with
# positive first jerk J, negative return jerk K and upper acceleration A.
function _keep_free(best,s::PVA{T},g,lim,pol,case,times,jerks) where T
    all(h -> 0 <= h <= floatmax(T),times) || return best
    duration = sum(times)
    0 < duration < Inf && (best === nothing || duration < profile_duration(best.profile)) || return best
    pr = Profile(T[x for x in times], T[pol*x for x in jerks])
    tr = TrajectoryResult(pr,integrate_profile(s,pr),case,Int(pol),true)
    _command_reaches(tr,g,lim) || return best
    _solver_limits(tr,lim) || return best
    return tr
end

# Both terminal derivatives are free. Follow the largest allowed jerk
# until reaching either the position, the acceleration cap or the speed cap.
function _position_only(s,g,lim,pol)
    (;v0,a0,dp,vmax,A,L,J,K) = _oriented_motion(s,g,lim,pol)
    vmax > 0 && dp > 0 || return nothing
    if v0==vmax && iszero(a0)
        return _keep_free(nothing,s,g,lim,pol,5,(dp/vmax,),(0.,))
    end
    cap = min(A,sqrt(a0^2+2J*(vmax-v0)))
    t1 = (cap-a0)/J
    0 <= t1 < Inf || return nothing
    distance(t) = step_pva(0.,v0,a0,J,t)[1] - dp
    cuts = [0.,t1]
    for t in _quadratic_roots(J/2,a0,v0)
        0<t<t1 && push!(cuts,t)
    end
    best = nothing
    for t in _bracketed_roots(distance,cuts)
        best = _keep_free(best,s,g,lim,pol,8,(t,),(J,))
    end
    best === nothing || return best
    p1,v1,_ = step_pva(0.,v0,a0,J,t1)
    if cap==A
        for h in _quadratic_roots(A/2,v1,p1-dp)
            best = _keep_free(best,s,g,lim,pol,7,(t1,h),(J,0.))
        end
        best === nothing || return best
    end
    cap > 0 || return nothing

    # For a later arrival, finish at vmax with acceleration c. Reduce
    # jerk before the speed cap. At c=0 the ramp can extend into a cruise.
    k = inv(J)-inv(K)
    required = a0>0 ? sqrt(max(0.,a0^2+2K*(vmax-v0))) : 0.
    lo = max(0.,L,required)
    lo <= cap || return nothing
    function ramp(c)
        b = min(A,sqrt((2*(vmax-v0)+a0^2/J-c^2/K)/k))
        rise,fall = max(0.,(b-a0)/J),(c-b)/K
        hold = b<A ? 0. : max(0.,(vmax-v0-(b+a0)*rise/2-(b+c)*fall/2)/b)
        p,v,_ = step_pva(0.,v0,a0,J,rise)
        p,v,_ = step_pva(p,v,b,0.,hold)
        return step_pva(p,v,b,K,fall)[1],(rise,hold,fall)
    end
    # The derivative changes sign when c*(b-c) = -2K*vmax. Split
    # both the capped and the uncapped branch at their turning points.
    split = [lo,cap]
    rhs = -2K*vmax
    for c in _quadratic_roots(1.,-A,rhs)
        lo<c<cap && push!(split,c)
    end
    for z in _quadratic_roots(inv(J)/k,2rhs-(2*(vmax-v0)+a0^2/J)/k,rhs^2)
        lo^2<z<cap^2 && push!(split,sqrt(z))
    end
    for c in _bracketed_roots(c -> ramp(c)[1]-dp,split)
        _,times = ramp(c)
        best = _keep_free(best,s,g,lim,pol,iszero(times[2]) ? 8 : 7,times,(J,0.,K))
    end
    if L>0
        # Zero acceleration is unavailable. If reducing jerk is not
        # enough, the motion can extend by holding the smallest allowed
        # acceleration and reaching the speed cap at the endpoint.
        best = _velocity_face(best,s,g,lim,typeof(g.a)(pol*L),(1,-1))
    elseif iszero(lo)
        p,times = ramp(0.)
        best = _keep_free(best,s,g,lim,pol,iszero(times[2]) ? 5 : 4,
                          (times...,(dp-p)/vmax),(J,0.,K,0.))
    end
    return best
end

# If terminal acceleration is prescribed, solve J then K with intermediate
# acceleration b. The velocity peak is at the end or at the last zero of a.
function _free_velocity(s,g,lim,polarities)
    best=nothing
    for pol in polarities
        (;v0,a0,af,dp,vmax,A,L,J,K) = _oriented_motion(s,g,lim,pol)
        L <= af <= A || continue
        lo = max(a0,af)
        k = 1/J-1/K
        hi = min(A,sqrt((2*(vmax-v0)+a0^2/J-max(0.,af)^2/K)/k))
        lo <= hi || continue
        function ramp(b)
            t1,t3 = (b-a0)/J,(af-b)/K
            p,v,_ = step_pva(0.,v0,a0,J,t1)
            return step_pva(p,v,b,K,t3)[1],v,t1,t3
        end
        # dp/db = k*(v0 - a0²/(2J) + af*b/K + (1/(2J)-1/K)*b²).
        split = [lo,hi]
        for b in _quadratic_roots(1/(2J)-1/K,af/K,v0-a0^2/(2J))
            lo<b<hi && push!(split,b)
        end
        for b in _bracketed_roots(b -> ramp(b)[1]-dp,split)
            _,_,t1,t3 = ramp(b)
            best = _keep_free(best,s,g,lim,pol,8,(t1,t3),(J,K))
        end
        if hi==A
            p,v,t1,t3 = ramp(A)
            for h in _quadratic_roots(A/2,v+A*t3,p-dp)
                best = _keep_free(best,s,g,lim,pol,7,(t1,h,t3),(J,0.,K))
            end
        end
        if af<=0 && A>0 && !iszero(vmax)
            approach = _ramp_to_speed(v0,a0,vmax,A,J,K)
            if approach!==nothing
                ts,p = approach
                last = af/K
                tail = step_pva(0.,vmax,0.,K,last)[1]
                wait = (dp-p-tail)/vmax
                best = _keep_free(best,s,g,lim,pol,iszero(ts[2]) ? 5 : 4,
                                  (ts...,wait,last),(J,0.,K,0.,K))
            end
        end
    end
    return iszero(g.a) ? best : _velocity_face(best,s,g,lim,g.a,polarities)
end
