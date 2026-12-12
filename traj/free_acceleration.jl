# Any feasible curve starts with the same acceleration. Even the fastest
# return toward zero must spend this much speed headroom before the earlier
# of the terminal time and zero acceleration. Do not silently allow an
# unavoidable excursion just because it is smaller than the endpoint tolerance.
function _pv_excursion(s,lim,duration)
    a = abs(s.a)
    iszero(a) && return false
    j = s.a > 0 ? -lim.j_min : lim.j_max
    headroom = s.a > 0 ? lim.v_max-s.v : s.v-lim.v_min
    u = min(duration,a/j)
    required = (a-j*u/2)*u
    slack = 64eps(typeof(s.v))*max(abs(s.v),abs(headroom),abs(required))
    return required > headroom+slack
end

# Extremal displacement at fixed time and terminal speed is obtained
# by putting acceleration as early (or, after reflection, as late) as
# possible. The non-cruising profile has the form J, 0, K, 0. Let b be
# its peak acceleration and c its free final acceleration.
function _pv_keep(best,s,g,lim,pol,case,times,jerks)
    all(t -> isfinite(t) && t >= -1e-11,times) || return best
    return _keep_free(best,s,g,lim,pol,case,map(t->max(t,0.),times),jerks)
end

function _pv_breaks!(cuts, values, lo, hi)
    for x in values
        lo < x < hi && push!(cuts,x)
    end
    return cuts
end

function _pv_squares!(cuts, squared, lo, hi)
    if squared >= 0
        a = sqrt(squared)
        _pv_breaks!(cuts,(-a,a),lo,hi)
    end
end

function _pv_ramps(best,s,g,lim,pol,m)
    (; v0,vf,a0,dp,A,L,J,K) = m
    j,k = inv(J),inv(K)
    D = j-k
    C = 2*(vf-v0)+a0^2*j
    # With no holds, D*b^2 + k*c^2 = C. Split both square-root
    # branches at b=0, b=a0, b=A and b=c. The other turning points
    # satisfy c*(c-b)=2K*vf, a quadratic in c^2 after elimination.
    z = 2K*vf
    critical = _quadratic_roots(j,-(2D*z+C),D*z^2)
    function residual(b,c)
        p,v,_ = step_pva(0.,v0,a0,J,(b-a0)/J)
        return step_pva(p,v,b,K,(c-b)/K)[1] - dp
    end
    if C < 0
        # Then |c|>|b|, so c<=b forces c<0. Parameterize by b to
        # keep the radicand strictly positive, even at the b=0 join.
        terminal(b) = -sqrt((D*b^2-C)/(-k))
        cuts = [a0,A]
        _pv_breaks!(cuts,(0.,),a0,A)
        _pv_squares!(cuts,(C-k*L^2)/D,a0,A)
        for y in critical
            y >= 0 && _pv_squares!(cuts,(C-k*y)/D,a0,A)
        end
        for b in _bracketed_roots(x->residual(x,terminal(x)),cuts)
            c = terminal(b)
            times = ((b-a0)/J,(c-b)/K)
            best = _pv_keep(best,s,g,lim,pol,8,times,(J,K))
        end
    else
        cuts = [L,A]
        _pv_breaks!(cuts,(0.,a0),L,A)
        for b in (a0,A)
            _pv_squares!(cuts,(C-D*b^2)/k,L,A)
        end
        _pv_squares!(cuts,C/j,L,A)
        for y in critical
            _pv_squares!(cuts,y,L,A)
        end
        for sign_b in (1.,-1.)
            peak(c) = sign_b*sqrt((C-k*c^2)/D)
            for c in _bracketed_roots(x->residual(peak(x),x),cuts)
                b = peak(c)
                times = ((b-a0)/J,(c-b)/K)
                best = _pv_keep(best,s,g,lim,pol,8,times,(J,K))
            end
        end
    end
    # Avoid subtracting nearly equal accelerations for a single short ramp.
    for t in _quadratic_roots(J/2,a0,v0-vf)
        best = _pv_keep(best,s,g,lim,pol,8,(t,),(J,))
    end
    return best
end

function _pv_hold(best,s,g,lim,pol,m,upper)
    (; v0,vf,a0,dp,A,L,J,K) = m
    top = upper ? A : L
    case = upper ? 7 : 6
    j,k = inv(J),inv(K)
    D = j-k
    C = 2*(vf-v0)+a0^2*j
    lo = upper ? L : a0
    cuts = [lo,A]
    _pv_breaks!(cuts,(0.,a0),lo,A)
    if upper
        # b=A, solve for c. Zero hold and stationary displacement.
        _pv_squares!(cuts,(C-D*A^2)/k,lo,A)
        _pv_breaks!(cuts,_quadratic_roots(1.,-A,-2K*vf),lo,A)
    else
        # c=L, solve for b. A final hold changes the turning equation.
        _pv_squares!(cuts,(C-k*L^2)/D,lo,A)
        _pv_breaks!(cuts,_quadratic_roots(D,k*L,2v0-j*a0^2),lo,A)
    end
    function equations(x)
        b,c = upper ? (A,x) : (x,L)
        rise,drop = (b-a0)/J,(c-b)/K
        p1,v1,_ = step_pva(0.,v0,a0,J,rise)
        p,v,_ = step_pva(p1,v1,b,K,drop)
        # A hold h adds top*h to speed and linear*h+top*h^2/2
        # to position. Eliminate h without dividing by a small cap.
        linear = upper ? v1+A*drop : v
        return p-dp, vf-v, linear, rise, drop
    end
    function residual(x)
        err,dv,linear,_,_ = equations(x)
        return top*err+dv*(linear+dv/2)
    end
    for x in _bracketed_roots(residual,cuts)
        err,dv,linear,rise,drop = equations(x)
        estimates = (iszero(top) ? 0. : dv/top,_quadratic_roots(top/2,linear,err)...)
        # A tiny plateau acceleration can make dv/top unreliable.
        # Choose the best fit to both equations for this same switch
        # before comparing the duration with a different solution.
        chosen = nothing
        mismatch = Inf
        for h in estimates
            isfinite(h) && h >= -1e-11 || continue
            error = max(abs(dv-top*h),abs(err+(linear+top*h/2)*h))
            error < mismatch || continue
            times = upper ? (rise,h,drop) : (rise,drop,h)
            jerks = upper ? (J,0.,K) : (J,K,0.)
            candidate = _pv_keep(nothing,s,g,lim,pol,case,times,jerks)
            if candidate !== nothing
                chosen,mismatch = candidate,error
            end
        end
        if chosen !== nothing && (best === nothing ||
                profile_duration(chosen.profile)<profile_duration(best.profile))
            best = chosen
        end
    end
    return best
end

function _pv_tail(vmax,vf,L,K)
    vf == vmax && return (0.,0.,0.)
    L < 0 && vf < vmax || return nothing
    c = max(L,-sqrt(2K*(vf-vmax)))
    h = c/K
    hold = c == L ? max(0.,(vf-vmax-c*h/2)/c) : 0.
    return (h,hold,0.)
end

function _free_acceleration(s,g,lim,polarities,cases)
    lim.v_min <= g.v <= lim.v_max || return nothing
    best = nothing
    for pol in polarities
        m = _oriented_motion(s,g,lim,pol)
        (;v0,vf,a0,dp,vmax,A,L,J,K) = m
        8 in cases && (best = _pv_ramps(best,s,g,lim,pol,m))
        7 in cases && (best = _pv_hold(best,s,g,lim,pol,m,true))
        6 in cases && (best = _pv_hold(best,s,g,lim,pol,m,false))
        if 2 in cases
            pair = _double_plateau(nothing,s,g,lim,pol,merge(m,(af=L,)))
            if pair !== nothing && _command_reaches(pair,g,lim) &&
               (best === nothing || profile_duration(pair.profile)<profile_duration(best.profile))
                best = pair
            end
        end
        L <= 0 <= A || continue
        before = _ramp_to_speed(v0,a0,vmax,A,J,K)
        tail = _pv_tail(vmax,vf,L,K)
        (before === nothing || tail === nothing) && continue
        approach,p1 = before
        p2,v2,a2 = step_pva(0.,vmax,0.,K,tail[1])
        p2 = step_pva(p2,v2,a2,0.,tail[2])[1]
        cruise = iszero(vmax) ? 0. : (dp-p1-p2)/vmax
        case = approach[2]>0 ? (tail[2]>0 ? 1 : 4) : (tail[2]>0 ? 3 : 5)
        case in cases || continue
        times = (approach...,cruise,tail...)
        best = _pv_keep(best,s,g,lim,pol,case,times,(J,0.,K,0.,K,0.,J))
    end
    return best
end

# A braking prefix can end one ulp outside its intended speed face or
# leave a tiny nonzero acceleration where the command returned to zero.
# Use the analytic boundary for constructing the suffix only. The final
# result is always reintegrated from the untouched starting state and
# checked against the original prefix and limits.
function _pv_recovery_start(initial::PVA{T},prefix,recovered,lim) where T
    profile_duration(prefix)>0 || return recovered
    feasibility_code(recovered.v,recovered.a,lim) == 0x00 || return recovered
    av = abs(initial.a)
    vv = max(abs(initial.v),abs(recovered.v))
    for (h,j) in zip(prefix.times,prefix.jerks)
        av = max(av,abs(j*h))
        vv = max(vv,av*h)
    end
    da = min(T(64)*eps(T)*av, _solver_tol(lim.a_min,lim.a_max,T(1e-6)))
    dv = min(T(64)*eps(T)*vv, _solver_tol(lim.v_min,lim.v_max,T(1e-6)))
    v = clamp(recovered.v,lim.v_min,lim.v_max)
    a = clamp(recovered.a,lim.a_min,lim.a_max)
    if lim.a_min <= 0 <= lim.a_max && abs(recovered.a) <= da
        a = zero(T)
    end
    abs(recovered.v-v)<=dv && abs(recovered.a-a)<=da || return recovered
    return PVA{T}(recovered.p,v,a)
end
