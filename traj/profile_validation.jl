# An absolute tolerance alone can erase an entire short move. Bound
# numerical slack in each component by the scale of the actual motion.
# Use the local travel terms, including opposing terms in a single phase.
function _command_reaches(tr::TrajectoryResult{T}, target, lim) where {T}
    origin,terminal = first(tr.knots),last(tr.knots)
    dp = target.p-origin.p
    pscale, vscale, ascale = abs(dp),abs(terminal.v),abs(terminal.a)
    for k in eachindex(tr.profile.times)
        s = tr.knots[k]
        h = tr.profile.times[k]
        da = abs(tr.profile.jerks[k])*h
        dv = (abs(s.a)+da/2)*h
        pscale = max(pscale,abs(s.p-origin.p),(abs(s.v)+dv)*h)
        vscale = max(vscale,abs(s.v),dv)
        ascale = max(ascale,abs(s.a),da)
    end
    rel = max(T(1e-6),T(64)*eps(T))
    ptol = min(T(1e-6),rel*pscale+4eps(max(abs(origin.p),abs(target.p))))
    abs(terminal.p-target.p) <= ptol || return false
    # A stationary command cannot move to even an adjacent float.
    !iszero(dp) && terminal.p==origin.p && return false
    vt = min(rel*vscale,_solver_tol(lim.v_min,lim.v_max,T(1e-6)))
    at = min(rel*ascale,_solver_tol(lim.a_min,lim.a_max,T(1e-6)))
    return (isnan(target.v) || abs(terminal.v-target.v)<=vt) &&
           (isnan(target.a) || abs(terminal.a-target.a)<=at)
end

# A TrajectoryResult contains mutable vector storage. Check its structural
# and physical consistency before using it as a cached solve.
_same_state(x, y) = x.p == y.p && x.v == y.v && x.a == y.a

function _check_knots(tr)
    pr = tr.profile
    length(pr.times) == length(pr.jerks) == length(tr.knots)-1 ||
        throw(ArgumentError("inconsistent phase and knot counts"))
    all(dt -> isfinite(dt) && dt >= 0, pr.times) && isfinite(profile_duration(pr)) &&
        all(isfinite, pr.jerks) || throw(ArgumentError("invalid trajectory commands"))
    s = first(tr.knots)
    all(isfinite,(s.p,s.v,s.a)) || throw(ArgumentError("non-finite trajectory state"))
    for i in eachindex(pr.times)
        p,v,a = step_pva(s.p,s.v,s.a,pr.jerks[i],pr.times[i])
        s = tr.knots[i+1]
        all(isfinite,(p,v,a)) && p == s.p && v == s.v && a == s.a ||
            throw(ArgumentError("trajectory knot $(i+1) disagrees with integrated commands"))
    end
end

# A recovery can start outside the box. Match its canonical command
# prefix, then check every phase after the recovery, including any suffix
# that was merged into the final braking command.
function _validated_recovery(tr::TrajectoryResult{T}, lim::Limits{T}) where {T}
    initial = first(tr.knots)
    feasibility_code(initial.v,initial.a,lim) != 0x00 || return nothing
    prefix, recovered = brake_to_feasible(initial,lim)
    feasibility_code(recovered.v,recovered.a,lim) == 0x00 || return nothing
    profile_duration(prefix)>0 || return nothing
    times,jerks = simplify_segments(tr.profile.times,tr.profile.jerks; t_tol=0)
    count = length(prefix.times)
    length(times) >= count || return nothing
    for i in 1:count
        prefix.jerks[i] == jerks[i] || return nothing
        if i < count
            times[i] == prefix.times[i] || return nothing
        else
            times[i] >= prefix.times[i] || return nothing
            times[i] -= prefix.times[i]
        end
    end
    suffix = Profile(times[count:end],jerks[count:end])
    tail = TrajectoryResult(suffix,integrate_profile(recovered,suffix),tr.case,tr.polarity,true)
    _solver_limits(tail,lim) || return nothing
    return (;prefix,recovered)
end

_base_limits(tr,lim) = _solver_limits(tr,lim) || _validated_recovery(tr,lim) !== nothing

function _check_timed_base(s, g, lim, tr::TrajectoryResult{T}) where {T}
    _check_knots(tr)
    _same_state(first(tr.knots),s) || throw(ArgumentError("base does not start at the requested state"))
    _command_reaches(tr,g,lim) || throw(ArgumentError("base does not reach the requested state"))
    box = Limits{T}(lim.v_max,lim.v_min,lim.a_max,lim.a_min,lim.j_max,lim.j_min)
    _base_limits(tr,box) || throw(ArgumentError("base violates the requested limits"))
end
