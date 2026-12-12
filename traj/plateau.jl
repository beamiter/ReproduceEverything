# In these coordinates J > 0, K < 0, and A and L are the upper and lower
# acceleration bounds. Reflecting the motion about its initial position
# covers negative polarity without a second set of equations.
function _oriented_motion(s, g, lim, pol)
    σ = Float64(pol)
    return (v0=σ*s.v, vf=σ*g.v, a0=σ*s.a, af=σ*g.a,
            dp=σ*(Float64(g.p)-s.p),
            vmax=σ*ifelse(pol>0,lim.v_max,lim.v_min),
            A=σ*ifelse(pol>0,lim.a_max,lim.a_min),
            L=σ*ifelse(pol>0,lim.a_min,lim.a_max),
            J=σ*ifelse(pol>0,lim.j_max,lim.j_min),
            K=σ*ifelse(pol>0,lim.j_min,lim.j_max))
end

# p(T) - p(T-t) preserves displacement, velocity and jerk. Acceleration
# changes sign and the former last plateau becomes the first.
_reverse_motion(m) = merge(m,(v0=m.vf,vf=m.v0,a0=-m.af,af=-m.a0,A=-m.L,L=-m.A))

function _keep_plateau(best,s::PVA{T},g,lim,case,pol,times,jerks) where T
    all(dt -> -1e-11 <= dt <= floatmax(T), times) || return best
    ts = T[max(0., dt) for dt in times]
    duration = sum(ts)
    0 < duration < Inf && (best === nothing || duration < profile_duration(best.profile)) || return best
    pr = Profile(ts, T[pol*j for j in jerks])
    tr = TrajectoryResult(pr, integrate_profile(s,pr),case,Int(pol),true)
    _goal_met(last(tr.knots),g,lim;tol=1e-7) && _solver_limits(tr,lim;tol=1e-7) || return best
    return tr
end

# Each interval ends at a turning point of f or the edge of its domain.
function _bracketed_roots(f, cuts)
    roots = Float64[]
    sort!(unique!(cuts))
    left = first(cuts)
    fl = f(left)
    abs(fl) <= 1e-10 && push!(roots,left)
    for right in @view cuts[2:end]
        fr = f(right)
        if isfinite(fl) && isfinite(fr) && !iszero(fl) && !iszero(fr) && signbit(fl) != signbit(fr)
            l,r = left,right
            while true
                mid = l+(r-l)/2
                l < mid < r || break
                if signbit(fl)==signbit(f(mid))
                    l=mid
                else
                    r=mid
                end
            end
            push!(roots,abs(f(l))<abs(f(r)) ? l : r)
        end
        abs(fr) <= 1e-10 && push!(roots,right)
        left,fl = right,fr
    end
    return roots
end

function _single_plateau(best,s,g,lim,pol,m,backward)
    (; v0, vf, a0, af, dp, vmax, A, L, J, K) = m
    # a0 → A, hold A, A → B, B → af. Velocity fixes the hold time
    # for any chosen B. The middle ramp need not cross zero acceleration.
    t1 = (A-a0)/J
    p1,v1,_ = step_pva(0.,v0,a0,J,t1)
    function constraints(B)
        t3 = (B-A)/K
        t4 = (af-B)/J
        # Without a hold the position and velocity residuals are c and
        # -dv. A hold h adds b*h + A*h²/2 in position and A*h in speed.
        p,v,_ = step_pva(p1,v1,A,K,t3)
        c = step_pva(p,v,B,J,t4)[1] - dp
        dv = vf-v1-((B+af)*t4+(A+B)*t3)/2
        b = v1+A*(t3+t4)
        return dv,b,c,t3,t4
    end
    function residual(B)
        dv,b,c,_,_ = constraints(B)
        return A*c+dv*(b+dv/2)
    end
    # v immediately before the last ramp is vf + (B²-af²)/(2J).
    lo = max(L,-sqrt(af^2+2J*(vmax-vf)))
    lo <= af || return best
    # The residual derivative is (1/J-1/K)*(B-A)*Q(B)/2, including
    # at A=0. Only roots of the quadratic Q can split the interval.
    cuts = [lo,af]
    for x in _quadratic_roots(1/J-1/K,A/K,2vf-af^2/J)
        lo<x<af && push!(cuts,x)
    end
    for B in _bracketed_roots(residual,cuts)
        dv,b,c,t3,t4 = constraints(B)
        # Dividing a small speed residual by a nearly zero cap can destroy
        # the time estimate. Recover the hold from the position equation
        # as well, including the limit A == 0. Verify the whole command.
        estimates = (iszero(A) ? 0. : dv/A, _quadratic_roots(A/2,b,c)...)
        # These are approximations to the same hold for this switch.
        # A slightly shorter estimate can be a less accurate one when A
        # is small. Compare both equations before comparing durations
        # across distinct switches.
        chosen = nothing
        error = Inf
        for h in estimates
            isfinite(h) && h >= -1e-11 || continue
            mismatch = max(abs(A*h-dv), abs(h*(b+A*h/2)+c))
            mismatch < error || continue
            ts,js = (t1,h,t3,t4),(J,0.,K,J)
            if backward
                ts,js = reverse(ts),reverse(js)
            end
            candidate = _keep_plateau(nothing,s,g,lim,backward ? 6 : 7,pol,ts,js)
            if candidate !== nothing
                chosen, error = candidate, mismatch
            end
        end
        if chosen !== nothing && (best === nothing ||
                profile_duration(chosen.profile) < profile_duration(best.profile))
            best = chosen
        end
    end
    return best
end

function _double_plateau(best,s,g,lim,pol,m)
    (; v0, vf, a0, af, dp, A, L, J, K) = m
    t1,t3,t5 = (A-a0)/J,(L-A)/K,(af-L)/J
    p1,v1,_ = step_pva(0.,v0,a0,J,t1)
    dv = vf-v1-(A+L)*t3/2-(L+af)*t5/2
    # Start from the shortest nonnegative pair of holds making A*h+L*k=dv.
    # An additional duration x is shared as (-L*x, A*x)/(A-L) so the
    # terminal velocity stays fixed and position becomes quadratic in x.
    h = dv>0 && A>0 ? dv/A : 0.
    k = dv<0 && L<0 ? dv/L : 0.
    p2,v2,_ = step_pva(p1,v1,A,0.,h)
    p3,v3,_ = step_pva(p2,v2,A,K,t3)
    p4,v4,_ = step_pva(p3,v3,L,0.,k)
    err = step_pva(p4,v4,L,J,t5)[1]-dp
    for x in _quadratic_roots(-A*L/(2*(A-L)),v2+A*t3/2,err)
        isfinite(x) && x>=-1e-11 || continue
        ts = (t1,h-L*x/(A-L),t3,k+A*x/(A-L),t5)
        best = _keep_plateau(best,s,g,lim,2,pol,ts,(J,0.,K,0.,J))
    end
    return best
end

function _ramp_to_speed(v,a,vmax,A,J,K)
    gain = vmax-v
    peak = sqrt((2gain+a^2/J)/(1/J-1/K))
    peak > A && iszero(A) && return nothing
    b = min(A,peak)
    b >= max(0.,a)-1e-10 || return nothing
    t1,t3 = (b-a)/J,-b/K
    h = peak>A && A>0 ? (gain-(b+a)*t1/2-b*t3/2)/A : 0.
    p,v,_ = step_pva(0.,v,a,J,t1)
    p,v,_ = step_pva(p,v,b,0.,h)
    p = step_pva(p,v,b,K,t3)[1]
    return (t1,h,t3),p
end

function _speed_plateau(best,s,g,lim,pol,m,cases)
    (; v0, vf, a0, af, dp, vmax, A, L, J, K) = m
    L <= 0 <= A || return best
    before = _ramp_to_speed(v0,a0,vmax,A,J,K)
    after = _ramp_to_speed(vf,-af,vmax,-L,J,K)
    (isnothing(before) || isnothing(after)) && return best
    first,p1 = before
    last,p2 = after
    coast = iszero(vmax) ? 0. : (dp-p1-p2)/vmax
    case = first[2]>0 ? (last[2]>0 ? 1 : 4) : (last[2]>0 ? 3 : 5)
    case in cases || return best
    ts = (first...,coast,reverse(last)...)
    return _keep_plateau(best,s,g,lim,case,pol,ts,(J,0.,K,0.,K,0.,J))
end

function _bounded_extremum(s::PVA{T},g::PVA{T},lim,cases,polarities) where T
    T in (Float32,Float64) || return nothing
    lim.v_min <= s.v <= lim.v_max && lim.v_min <= g.v <= lim.v_max &&
        lim.a_min <= s.a <= lim.a_max && lim.a_min <= g.a <= lim.a_max || return nothing
    best = nothing
    for pol in polarities
        pol in (-1,1) || continue
        m = _oriented_motion(s,g,lim,pol)
        7 in cases && (best = _single_plateau(best,s,g,lim,pol,m,false))
        6 in cases && (best = _single_plateau(best,s,g,lim,pol,_reverse_motion(m),true))
        2 in cases && (best = _double_plateau(best,s,g,lim,pol,m))
        best = _speed_plateau(best,s,g,lim,pol,m,cases)
    end
    return best
end
