# Two rods, three spatial components each. Work on small tuples in the
# per-frame path and expose ordinary matrices at the public API boundary.
_column(M,i) = (M[1,i],M[2,i],M[3,i])
_xyz(x) = (x[1],x[2],x[3])
_columns((a,b)) = [a[1] b[1]; a[2] b[2]; a[3] b[3]]
_cross(u,v) = (u[2]*v[3]-u[3]*v[2],u[3]*v[1]-u[1]*v[3],u[1]*v[2]-u[2]*v[1])
_dot(u,v) = u[1]*v[1] + u[2]*v[2] + u[3]*v[3]
_rotate_x((s,c),x) = (x[1],c*x[2]-s*x[3],s*x[2]+c*x[3])
_rotate_y((s,c),x) = (c*x[1]+s*x[3],x[2],-s*x[1]+c*x[3])
const PITCH_AXIS = (0.,1.,0.)

function _foot_frame(g,q)
    checkpair(q)
    pitch,roll=sincos(q[1]),sincos(q[2])
    origin=_xyz(g.pitch_origin)
    offset=_xyz(g.roll_offset)
    sites=ntuple(2) do i
        site=offset .+ _rotate_x(roll,_column(g.foot_sites,i))
        origin .+ _rotate_y(pitch,site)
    end
    return (sites=sites,roll_axis=(pitch[2],0.,-pitch[1]),
            roll_origin=origin .+ _rotate_y(pitch,offset))
end

function _cranks(g,m)
    checkpair(m)
    ntuple(2) do i
        x=_rotate_x(sincos(m[i]),_column(g.crank_sites,i))
        R=g.crank_rotation
        displacement=ntuple(k->R[k,1]*x[1]+R[k,2]*x[2]+R[k,3]*x[3],3)
        _column(g.motors,i) .+ displacement
    end
end

anchors(g::Geometry,q) = _columns(_foot_frame(g,q).sites)
crank_tips(g::Geometry,m) = _columns(_cranks(g,m))

"Rod length errors (m). q = [pitch,roll], m = [motor A,motor B]."
function residual(g,q,m)
    p,c=_foot_frame(g,q).sites,_cranks(g,m)
    [sqrt(sum(abs2,c[i] .- p[i]))-g.lengths[i] for i in 1:2]
end

function _inverse(g,q,sites,seed,enforce_limits)
    ntuple(2) do i
        # Transform the anchor to the motor's zero-angle frame.
        u=sites[i] .- _column(g.motors,i)
        d=ntuple(k -> _dot(_column(g.crank_rotation,k),u),3)
        s=_column(g.crank_sites,i)
        a=d[2]*s[2]+d[3]*s[3]
        b=-d[2]*s[3]+d[3]*s[2]
        c=(_dot(d,d)+_dot(s,s)-g.lengths[i]^2)/2-d[1]*s[1]
        r=hypot(a,b)
        r > 1e-14 || throw(DomainError(q,"degenerate crank circle"))
        abs(c) <= r+1e-13 || throw(DomainError(q,"rod cannot reach crank"))
        phi=atan(b,a)
        delta=acos(clamp(c/r,-1,1))
        best=NaN
        for t in (phi+delta,phi-delta)
            if enforce_limits
                lo,hi=g.motor_limits[i,1],g.motor_limits[i,2]
                first_turn=ceil((lo-t-1e-12)/(2pi))
                last_turn=floor((hi-t+1e-12)/(2pi))
                first_turn<=last_turn || continue
                # The closest winding of each branch is one of the two
                # integers bracketing the seed. Avoid enumerating every turn.
                k=clamp(floor((seed[i]-t)/(2pi)),first_turn,last_turn)
                candidate=t+2pi*k
                if k<last_turn
                    next=t+2pi*(k+1)
                    abs(next-seed[i]) < abs(candidate-seed[i]) && (candidate=next)
                end
            else
                candidate=seed[i]+wrap(t-seed[i])
            end
            if isnan(best) || abs(candidate-seed[i]) < abs(best-seed[i])
                best=Float64(candidate)
            end
        end
        isfinite(best) || throw(DomainError(q,"closure exists outside motor range"))
        best
    end
end

"Analytic rod closure, selecting the branch nearest seed within motor limits."
function inverse_kinematics(g,q; seed=(0.,0.),enforce_limits=true)
    checkpair(seed)
    collect(_inverse(g,q,_foot_frame(g,q).sites,seed,enforce_limits))
end

# Derivatives of half the squared rod length. Each motor affects only
# its own rod, so the motor Jacobian is diagonal.
function _rods(g,frame,m)
    c=_cranks(g,m)
    axis=_column(g.crank_rotation,1)
    ntuple(2) do i
        p=frame.sites[i]
        d=c[i] .- p
        pitch=_cross(PITCH_AXIS,p .- _xyz(g.pitch_origin))
        roll=_cross(frame.roll_axis,p .- frame.roll_origin)
        motor=_cross(axis,c[i] .- _column(g.motors,i))
        (d=d,pitch=pitch,roll=roll,motor=motor,denominator=_dot(d,motor),
         error=sqrt(_dot(d,d))-g.lengths[i])
    end
end

"Analytic constraint derivatives of the two rod closures."
function constraint_jacobians(g,q,m)
    a,b=_rods(g,_foot_frame(g,q),m)
    jq=[-_dot(a.d,a.pitch) -_dot(a.d,a.roll); -_dot(b.d,b.pitch) -_dot(b.d,b.roll)]
    return jq, [a.denominator 0.; 0. b.denominator]
end

function _transmission(rods,m,tolerance)
    maximum(r->abs(r.error),rods) <= tolerance || throw(ArgumentError("state is not closed"))
    minimum(r->abs(r.denominator),rods)>1e-10 || throw(DomainError(m,"crank near singularity"))
    return map(rods) do r
        (_dot(r.d,r.pitch)/r.denominator,_dot(r.d,r.roll)/r.denominator)
    end
end

"J = ∂motor/∂ankle. Checks closure and singularity before solving."
function transmission(g,q,m=inverse_kinematics(g,q); tolerance=1e-8)
    isfinite(tolerance) && tolerance > 0 || throw(ArgumentError("tolerance must be finite and positive"))
    a,b=_transmission(_rods(g,_foot_frame(g,q),m),m,tolerance)
    [a[1] a[2]; b[1] b[2]]
end

_apply_rows(rows,x) = map(row->row[1]*x[1]+row[2]*x[2],rows)

# Differentiate d⋅d/2 twice. The second derivative contains both the
# centripetal terms and the mixed pitch/roll term of the moving roll axis.
function _acceleration(g,frame,rods,v,a,speed)
    axis=_column(g.crank_rotation,1)
    ntuple(2) do i
        r=rods[i]
        foot_velocity=v[1].*r.pitch .+ v[2].*r.roll
        relative=speed[i].*r.motor .- foot_velocity
        foot_accel=a[1].*r.pitch .+ a[2].*r.roll .+
            v[1]^2 .* _cross(PITCH_AXIS,r.pitch) .+
            (2v[1]*v[2]) .* _cross(PITCH_AXIS,r.roll) .+
            v[2]^2 .* _cross(frame.roll_axis,r.roll)
        radial=speed[i]^2 .* _cross(axis,r.motor)
        (_dot(r.d,foot_accel .- radial)-_dot(relative,relative))/r.denominator
    end
end

"""
    motor_acceleration(g, q, v, a; motors=inverse_kinematics(g, q))

Map pitch/roll velocity and acceleration to motor acceleration in rad/s²,
including the curvature of the linkage. Supply the motor angles to evaluate
a specific closed assembly branch. No finite differences are used.
"""
function motor_acceleration(g,q,v,a; motors=inverse_kinematics(g,q))
    checkpair(v)
    checkpair(a)
    frame=_foot_frame(g,q)
    rods=_rods(g,frame,motors)
    rows=_transmission(rods,motors,1e-8)
    T=promote_type(Float64,typeof(float(v[1])),typeof(float(v[2])))
    velocity=(T(v[1]),T(v[2]))
    result=_acceleration(g,frame,rods,velocity,a,_apply_rows(rows,velocity))
    all(isfinite,result) || throw(ArgumentError("mapped motor acceleration is not finite"))
    return collect(result)
end
