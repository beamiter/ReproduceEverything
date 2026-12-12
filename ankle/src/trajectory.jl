function _derivative_input(x,n,name)
    x===nothing && return nothing
    x isa AbstractMatrix && size(x)==(2,n) ||
        throw(ArgumentError("$name must have shape (2, N)"))
    all(z -> z isa Real && !(z isa Bool) && isfinite(z),x) ||
        throw(ArgumentError("$name must contain finite non-Boolean real values"))
    result=Float64.(x)
    all(isfinite,result) || throw(ArgumentError("$name must remain finite in Float64"))
    return result
end

function _motor_bound(x,inputs,name)
    pair=x isa Real ? (x,x) : x
    (pair isa AbstractVector || pair isa Tuple) && length(pair)==2 ||
        throw(ArgumentError("$name must be a scalar or a pair of motor limits"))
    all(z -> z isa Real && !(z isa Bool) && z>=0 && (isfinite(Float64(z)) || z==Inf),pair) ||
        throw(ArgumentError("$name must be nonnegative, optionally Inf"))
    inputs===nothing && any(isfinite,pair) &&
        throw(ArgumentError("$name needs the corresponding ankle derivatives"))
    return (Float64(pair[1]),Float64(pair[2]))
end

_within_motor_limits(g,m) =
    all(k -> g.motor_limits[k,1]-1e-12 <= m[k] <= g.motor_limits[k,2]+1e-12,1:2)
_within_derivative_limits(values,limits) =
    all(k -> isfinite(values[k]) && abs(values[k])<=limits[k],1:2)

# For a 2x2 matrix, σ_min/σ_max = |det J|/σ_max². Scale first and
# compensate the determinant near cancellation. This avoids a general SVD
# and its workspace on every sample.
function _reciprocal_condition(rows)
    (a,b),(c,d)=rows
    scale=max(abs(a),abs(b),abs(c),abs(d))
    isfinite(scale) && scale>0 || return 0.
    a,b,c,d=a/scale,b/scale,c/scale,d/scale
    largest=(hypot(a+d,b-c)+hypot(a-d,b+c))/2
    bc=b*c
    det=fma(a,d,-bc)+fma(-b,c,bc)
    return min(1.,abs(det)/largest^2)
end

"""
    analyze_trajectory(g, times, angles; ankle_velocities=nothing,
                       ankle_accelerations=nothing, include_transmission=true,
                       seed=[0.0,0.0], max_motor_step=Inf, max_motor_speed=Inf,
                       max_motor_acceleration=Inf, singularity_tolerance=1e-8)

Analyze sampled ankle motion. Angles and their optional derivatives have
shape (2, N), with [pitch, roll] in each column. Times must increase strictly.
Acceleration mapping needs velocity as well. Both mappings are instantaneous,
without finite differences across frames. Motor derivative bounds are absolute
values in rad/s and rad/s². Pass one value for both motors or an A/B pair.

Each successful frame seeds the next IK. Any failed frame resets the next seed
to the original seed, recorded by `diagnostics[i].seed_source == :restart`.
Finite motor positions can still violate limits or have a singular transmission.
Check `valid` and the diagnostic flags before consuming them. An unreachable
frame has NaN motor positions. Unavailable Jacobians and derivatives are NaN.

`max_motor_step` optionally rejects an adjacent motor jump in radians.
Nearest-seed IK by itself does not prove continuous motion between samples.
Mechanical-limit diagnostics use the measured G1 stop polygon.
"""
function analyze_trajectory(g::Geometry,times::AbstractVector,angles::AbstractMatrix;
                            ankle_velocities=nothing,ankle_accelerations=nothing,
                            include_transmission::Bool=true,seed=(0.,0.),
                            max_motor_step::Real=Inf,max_motor_speed=Inf,
                            max_motor_acceleration=Inf,singularity_tolerance::Real=1e-8)
    n=length(times)
    n>0 || throw(ArgumentError("trajectory must contain at least one frame"))
    size(angles)==(2,n) || throw(ArgumentError("angles must have shape (2, N), one frame per column"))
    finite_real(x)=x isa Real && !(x isa Bool) && isfinite(x)
    all(finite_real,times) && all(finite_real,angles) ||
        throw(ArgumentError("times and angles must contain finite non-Boolean real values"))
    checkpair(seed)
    t=Float64.(times)
    q=Float64.(angles)
    initial_seed=(Float64(seed[1]),Float64(seed[2]))
    all(isfinite,t) && all(isfinite,q) && all(isfinite,initial_seed) ||
        throw(ArgumentError("trajectory inputs must remain finite in Float64"))
    all(i -> t[i] > t[i-1],2:n) ||
        throw(ArgumentError("times must increase strictly in Float64"))
    (!(max_motor_step isa Bool) && max_motor_step>0 && !isnan(max_motor_step)) ||
        throw(ArgumentError("max_motor_step must be positive, optionally Inf"))
    !(singularity_tolerance isa Bool) && isfinite(singularity_tolerance) && 0<singularity_tolerance<1 ||
        throw(ArgumentError("singularity_tolerance must be finite and in (0,1)"))
    velocities=_derivative_input(ankle_velocities,n,"ankle_velocities")
    accelerations=_derivative_input(ankle_accelerations,n,"ankle_accelerations")
    velocities===nothing && accelerations!==nothing &&
        throw(ArgumentError("ankle_accelerations also require ankle_velocities"))
    vmax=_motor_bound(max_motor_speed,velocities,"max_motor_speed")
    amax=_motor_bound(max_motor_acceleration,accelerations,"max_motor_acceleration")

    motors=fill(NaN,2,n)
    rod_errors=fill(NaN,2,n)
    motor_velocities=velocities===nothing ? nothing : fill(NaN,2,n)
    motor_accelerations=accelerations===nothing ? nothing : fill(NaN,2,n)
    jacobians=include_transmission ? fill(NaN,2,2,n) : nothing
    valid=falses(n)
    diagnostics=Vector{NamedTuple}(undef,n)
    previous=nothing
    for i in 1:n
        posture=(q[1,i],q[2,i])
        frame=_foot_frame(g,posture)
        source=previous===nothing ? (i==1 ? :initial : :restart) : :previous
        ik_seed=previous===nothing ? initial_seed : previous
        status=:ok
        message=""
        m=rows=speed=accel=nothing
        motor_ok=speed_ok=accel_ok=missing
        mechanical_ok=mechanical_limits(posture)
        condition=change=NaN
        try
            m=_inverse(g,posture,frame.sites,ik_seed,true)
        catch error
            error isa DomainError || rethrow()
            # A closed but unconstrained solution distinguishes a motor limit
            # from unreachable geometry. It must never seed the next sample.
            try
                m=_inverse(g,posture,frame.sites,ik_seed,false)
                status=:motor_limit
            catch second
                second isa DomainError || rethrow()
                status=:unreachable
            end
            message=sprint(showerror,error)
        end
        if m!==nothing
            rods=_rods(g,frame,m)
            motors[1,i],motors[2,i]=m
            rod_errors[1,i],rod_errors[2,i]=rods[1].error,rods[2].error
            motor_ok=_within_motor_limits(g,m)
            previous!==nothing && (change=max(abs(m[1]-previous[1]),abs(m[2]-previous[2])))
            if !all(r -> abs(r.error)<=1e-8,rods)
                status=:closure_error
                message="rod closure exceeds 1e-8 m"
            elseif !motor_ok
                status=:motor_limit
                isempty(message) && (message="motor angle is outside its permitted range")
            end
            if status==:ok
                try
                    rows=_transmission(rods,m,1e-8)
                    ratio=_reciprocal_condition(rows)
                    condition=inv(ratio)
                    if ratio<=singularity_tolerance
                        status=:singular
                        message="ankle transmission is singular or ill-conditioned"
                    end
                catch error
                    error isa DomainError || rethrow()
                    status=:singular
                    condition=Inf
                    message=sprint(showerror,error)
                end
            end
            if status==:ok && velocities!==nothing
                v=(velocities[1,i],velocities[2,i])
                speed=_apply_rows(rows,v)
                speed_ok=_within_derivative_limits(speed,vmax)
                if !all(isfinite,speed)
                    status=:velocity_overflow
                    message="mapped motor velocity is not finite"
                elseif !speed_ok
                    status=:motor_speed_limit
                    message="motor speeds $speed exceed limits $vmax rad/s"
                elseif accelerations!==nothing
                    a=(accelerations[1,i],accelerations[2,i])
                    accel=_acceleration(g,frame,rods,v,a,speed)
                    accel_ok=_within_derivative_limits(accel,amax)
                    if !all(isfinite,accel)
                        status=:acceleration_overflow
                        message="mapped motor acceleration is not finite"
                    elseif !accel_ok
                        status=:motor_acceleration_limit
                        message="motor accelerations $accel exceed limits $amax rad/s²"
                    end
                end
            end
            if status==:ok && previous!==nothing && change>max_motor_step
                status=:branch_jump
                message="adjacent motor change exceeds max_motor_step"
            end
            if status==:ok && !mechanical_ok
                status=:mechanical_limit
                message="posture is outside the measured G1 stop polygon"
            end
        end
        valid[i]=status==:ok
        # Only publish derivatives after every check, including branch
        # continuity and stops. Invalid samples keep their original NaNs.
        previous=valid[i] ? m : nothing
        if valid[i]
            if include_transmission
                jacobians[1,1,i],jacobians[1,2,i]=rows[1]
                jacobians[2,1,i],jacobians[2,2,i]=rows[2]
            end
            if speed!==nothing
                motor_velocities[1,i],motor_velocities[2,i]=speed
            end
            if accel!==nothing
                motor_accelerations[1,i],motor_accelerations[2,i]=accel
            end
        end
        diagnostics[i]=(status=status,message=message,seed_source=source,
                        motor_limits_ok=motor_ok,mechanical_limits_ok=mechanical_ok,
                        motor_speed_ok=speed_ok,motor_acceleration_ok=accel_ok,
                        motor_change=change,transmission_condition=condition)
    end
    return (times=t,ankle_positions=q,motor_positions=motors,rod_errors=rod_errors,
            motor_velocities=motor_velocities,motor_accelerations=motor_accelerations,
            transmissions=jacobians,valid=valid,diagnostics=diagnostics)
end
