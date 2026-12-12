using LinearAlgebra: qr, svdvals, LowerTriangular

"""
    JerkBasis(durations)
    JerkBasis(phases, duration)

A fixed grid of at least three positive jerk intervals. Each axis has
three linear constraints for final position, velocity and acceleration.
The remaining coefficients span motions that preserve both boundary
states. Calculations and returned trajectories use Float64.

The basis is weighted by time, so squared coordinate differences equal
mean squared jerk differences for trajectories with the same boundaries.
Reuse it for multiple boundary pairs and keep its internal storage unchanged.
"""
struct JerkBasis{Q}
    times::Vector{Float64}
    duration::Float64
    weights::Vector{Float64}
    rotation::Q
    triangular::Matrix{Float64}
end

function JerkBasis(durations::AbstractVector{<:Real})
    length(durations)>=3 || throw(ArgumentError("need at least three jerk intervals"))
    all(h -> !(h isa Bool) && 0<h<Inf,durations) ||
        throw(ArgumentError("intervals must be positive and finite"))
    times = Float64[h for h in durations]
    total = sum(times)
    isfinite(total) && all(>(0),times) ||
        throw(ArgumentError("intervals must be representable in Float64"))
    weights = sqrt.(times ./ total)
    all(>(0),weights) || throw(ArgumentError("unresolvable relative interval"))
    # Column k integrates (1-t)^k on the normalized interval. With
    # u_i = sqrt(dt_i/T)*jerk_i, A' * u gives the three scaled changes.
    A = Matrix{Float64}(undef,length(times),3)
    tail = 0.
    for i in reverse(eachindex(times))
        h = times[i]/total
        A[i,1] = weights[i]
        A[i,2] = weights[i]*(2tail+h)
        A[i,3] = weights[i]*(3tail*(tail+h)+h^2)
        tail += h
    end
    factor = qr(A)
    R = factor.R
    singular = svdvals(R)
    last(singular)>first(singular)*length(times)*eps(Float64) ||
        throw(ArgumentError("grid does not resolve three independent terminal conditions"))
    return JerkBasis(times,total,weights,factor.Q,R)
end

function JerkBasis(phases::Integer,duration::Real)
    3<=phases<=typemax(Int) || throw(ArgumentError("need at least three jerk intervals"))
    !(duration isa Bool) && 0<duration<Inf ||
        throw(ArgumentError("duration must be positive and finite"))
    return JerkBasis(fill(Float64(duration)/phases,Int(phases)))
end

"""Number of independent coefficients per axis."""
jerk_dimension(basis::JerkBasis) = length(basis.times)-3

function _check_jerk_basis(b)
    n = length(b.times)
    n>=3 && size(b.rotation)==(n,n) && length(b.weights)==n &&
        sum(b.times)==b.duration && size(b.triangular)==(3,3) &&
        all(i -> b.weights[i]==sqrt(b.times[i]/b.duration),eachindex(b.times)) ||
        throw(ArgumentError("the jerk grid no longer matches its factorization"))
end

function _coordinate_matrix(x, rows, cols, label)
    size(x)==(rows,cols) || throw(DimensionMismatch("$label must have shape ($rows, $cols)"))
    eltype(x)<:Real && all(z -> !(z isa Bool) && isfinite(Float64(z)),x) ||
        throw(ArgumentError("$label must be finite in Float64"))
    return Matrix{Float64}(x)
end

"""
    jerk_coordinates(basis, jerks)
    jerk_coordinates(basis, segment::SyncResult)

Retain the free coordinates of a matrix shaped (axes, phases). Reconstruct
with the original endpoints for a round trip, or new endpoints for the
nearest jerk profile in the time-weighted squared norm on the same grid.
"""
function jerk_coordinates(basis::JerkBasis,jerks::AbstractMatrix)
    _check_jerk_basis(basis)
    size(jerks,1)>0 || throw(ArgumentError("need at least one axis"))
    j = _coordinate_matrix(jerks,size(jerks,1),length(basis.times),"jerks")
    coefficients = basis.rotation' * (basis.weights .* transpose(j))
    all(isfinite,coefficients) || throw(OverflowError("jerk coordinates exceed Float64 range"))
    return permutedims(coefficients[4:end,:])
end

function jerk_coordinates(basis::JerkBasis,sr::SyncResult)
    _plan_dimensions([sr])
    sr.duration == basis.duration && all(t -> t.profile.times==basis.times,sr.trajectories) ||
        throw(ArgumentError("the sampled segment must use this exact grid"))
    commands = permutedims(reduce(hcat,[t.profile.jerks for t in sr.trajectories]))
    return jerk_coordinates(basis,commands)
end

function _jerk_boundaries(basis,starts,goals)
    _check_jerk_basis(basis)
    !isempty(starts) && length(starts)==length(goals) ||
        throw(DimensionMismatch("provide one start and one goal per axis"))
    all(s -> all(x->isfinite(Float64(x)),(s.p,s.v,s.a)),starts) &&
        all(g -> all(x->isfinite(Float64(x)),(g.p,g.v,g.a)),goals) ||
        throw(ArgumentError("all boundary components must be finite"))
    t = basis.duration
    rhs = zeros(3,length(starts))
    for (i,(s,g)) in enumerate(zip(starts,goals))
        a,v = Float64(s.a),Float64(s.v)
        rhs[1,i] = (Float64(g.a)-a)/t
        rhs[2,i] = 2*((Float64(g.v)-v)/t-a)/t
        rhs[3,i] = 6*(((Float64(g.p)-Float64(s.p))/t-v)/t-a/2)/t
    end
    all(isfinite,rhs) || throw(OverflowError("boundary moments exceed Float64 range"))
    return LowerTriangular(basis.triangular') \ rhs
end

function _reconstruct_jerks(basis,fixed,coords)
    coefficients = vcat(fixed,transpose(coords))
    jerks = (basis.rotation * coefficients) ./ basis.weights
    all(isfinite,jerks) || throw(OverflowError("nonfinite reconstructed jerk"))
    return jerks
end

function _jerk_segment(basis,starts,goals,jerks,limits=nothing,tol=0.)
    trajectories = TrajectoryResult{Float64}[]
    for (i,(s,g)) in enumerate(zip(starts,goals))
        if limits !== nothing
            lim = limits[i]
            all(j -> lim.j_min-tol<=j<=lim.j_max+tol, view(jerks,:,i)) || return nothing
        end
        initial = PVA{Float64}(s.p,s.v,s.a)
        pr = Profile(copy(basis.times),jerks[:,i])
        tr = TrajectoryResult(pr,integrate_profile(initial,pr),0,1,true)
        final = last(tr.knots)
        if !endpoint_within_tol(tr,g;atol=1e-8) ||
           (g.p!=s.p && initial.p==final.p) ||
           !all(z -> isfinite(z.p) && isfinite(z.v) && isfinite(z.a),tr.knots)
            throw(ArgumentError("the grid and requested states lost endpoint precision"))
        end
        limits===nothing || within_limits(tr,limits[i];tol) || return nothing
        push!(trajectories,tr)
    end
    return SyncResult(trajectories,basis.duration)
end

"""
    jerk_plan(basis, starts, goals[, coordinates])

Construct a synchronized segment satisfying fully specified PVA endpoints.
`coordinates` has shape (axes, number of phases minus three). Omitting it
selects minimum integrated squared jerk on this grid. Check physical limits
separately or supply them to [`bounded_jerk_plan`](@ref).
"""
function jerk_plan(basis::JerkBasis,starts::AbstractVector{<:PVA},goals::AbstractVector{<:PVA},
                   coordinates::AbstractMatrix=zeros(length(starts),jerk_dimension(basis)))
    fixed = _jerk_boundaries(basis,starts,goals)
    c = _coordinate_matrix(coordinates,length(starts),jerk_dimension(basis),"coordinates")
    return _jerk_segment(basis,starts,goals,_reconstruct_jerks(basis,fixed,c))
end

"""
    bounded_jerk_plan(basis, starts, goals, limits, proposal;
                      reference=nothing, tol=1e-9, iterations=48)

Try the proposed free coordinates, then reduce their deviation from a
feasible reference if needed. All axes use the same interpolation fraction.
Omitting the reference uses zero free coordinates. This reference minimizes
integrated squared jerk but may violate a box constraint. In that case a
rejected proposal requires a different feasible reference.

Return `segment`, `fraction` and `upper_fraction`. If the proposal is valid,
both fractions are one. Otherwise the retained fraction passes the continuous
checks and the upper fraction is the last failing trial. The result is
constrained to this line between the two commands. All phase-interior speed
extrema are included in the box check.
"""
function bounded_jerk_plan(basis::JerkBasis,starts::AbstractVector{<:PVA},
                           goals::AbstractVector{<:PVA},limits::AbstractVector{<:Limits},
                           proposal::AbstractMatrix;reference=nothing,
                           tol::Real=1e-9,iterations::Integer=48)
    n, m = length(starts), jerk_dimension(basis)
    length(limits)==n || throw(DimensionMismatch("provide one limit box per axis"))
    Base.require_one_based_indexing(limits)
    isfinite(Float64(tol)) && tol>=0 || throw(ArgumentError("invalid limit tolerance"))
    !(iterations isa Bool) && 1<=iterations<=typemax(Int) ||
        throw(ArgumentError("iterations must be a positive integer"))
    fixed = _jerk_boundaries(basis,starts,goals)
    trial = _coordinate_matrix(proposal,n,m,"proposal")
    raw = _reconstruct_jerks(basis,fixed,trial)
    checked(j) = _jerk_segment(basis,starts,goals,j,limits,Float64(tol))
    proposed = checked(raw)
    proposed!==nothing && return (segment=proposed,fraction=1.,upper_fraction=1.)

    ref = reference===nothing ? zeros(n,m) : _coordinate_matrix(reference,n,m,"reference")
    baseline = _reconstruct_jerks(basis,fixed,ref)
    best = checked(baseline)
    best===nothing && throw(ArgumentError("provide a feasible reference on this grid"))
    # PVA and jerk are affine in the command at every instant. Every box
    # therefore cuts out an interval of fractions containing zero.
    left,right = 0.,1.
    command = similar(raw)
    for _ in 1:iterations
        mid = (left+right)/2
        left < mid < right || break
        command .= (1-mid).*baseline .+ mid.*raw
        segment = checked(command)
        if segment===nothing
            right=mid
        else
            left,best=mid,segment
        end
    end
    return (segment=best,fraction=left,upper_fraction=right)
end
