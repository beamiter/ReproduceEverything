# Geometry source: Kevin Zakka and Qiayuan Liao, Closing the Loop (2026), Apache-2.0.
# See ../assets/NOTICE. Julia solver and SVG renderer are independently implemented.
module ParallelAnkle
using LinearAlgebra
export Geometry, g1_geometry, anchors, crank_tips, residual, inverse_kinematics,
       forward_kinematics, transmission, motor_velocity, ankle_torque,
       reflected_inertia, mechanical_limits, svg_view, analyze_trajectory

"G1 left ankle, metres/radians, expressed in the shank frame. A then B motor order."
struct Geometry
    pitch_origin::Vector{Float64}
    roll_offset::Vector{Float64}
    foot_sites::Matrix{Float64}
    motors::Matrix{Float64}
    crank_sites::Matrix{Float64}
    crank_rotation::Matrix{Float64}
    lengths::Vector{Float64}
    motor_limits::Matrix{Float64}
end
rx(t) = [1.0 0 0; 0 cos(t) -sin(t); 0 sin(t) cos(t)]
ry(t) = [cos(t) 0 sin(t); 0 1.0 0; -sin(t) 0 cos(t)]
wrap(t) = atan(sin(t), cos(t))
function g1_geometry()
    # From Zakka/Liao tendon_motors.xml, not inferred from pictures.
    Geometry([0,-9.4445e-5,-0.30001], [0,0,-0.017558],
      [0.022 0.022; 0.015 -0.015; 0.0079999 0.0079999],
      [0.039941 0.045763; -4.6937e-5 -2.647e-5; -0.14991 -0.085014],
      [0.0 0; 0.016626 -0.016484; -0.0035474 -0.0041567],
      ry(2atan(0.0101738, 0.999948)), [0.15714,0.221671],
      [-0.820305 1.48353; -1.48353 0.820305])
end
function checkpair(x)
    length(x)==2 && all(isfinite,x) || throw(ArgumentError("expected two finite angles"))
end
function anchors(g::Geometry,q)
    checkpair(q)
    g.pitch_origin .+ ry(q[1]) * (g.roll_offset .+ rx(q[2])*g.foot_sites)
end
function crank_tips(g::Geometry,m)
    checkpair(m)
    hcat((g.motors[:,i]+g.crank_rotation*rx(m[i])*g.crank_sites[:,i] for i in 1:2)...)
end
"Rod length errors (m); q = [pitch,roll], m = [motor A,motor B]."
residual(g,q,m) = vec(sqrt.(sum(abs2,crank_tips(g,m)-anchors(g,q);dims=1))) - g.lengths

"Analytic rod closure, selecting the branch nearest seed within motor limits."
function inverse_kinematics(g,q; seed=[0.0,0.0], enforce_limits=true)
    checkpair(seed)
    p=anchors(g,q); m=zeros(2)
    for i in 1:2
        # Transform foot anchor into the motor's zero-angle frame.
        d=g.crank_rotation'*(p[:,i]-g.motors[:,i]); s=g.crank_sites[:,i]
        a=d[2]*s[2]+d[3]*s[3]; b=-d[2]*s[3]+d[3]*s[2]
        c=(sum(abs2,d)+sum(abs2,s)-g.lengths[i]^2)/2-d[1]*s[1]
        r=hypot(a,b)
        r > 1e-14 || throw(DomainError(q,"degenerate crank circle"))
        abs(c) <= r+1e-13 || throw(DomainError(q,"rod cannot reach crank"))
        phi=atan(b,a); delta=acos(clamp(c/r,-1,1))
        candidates=Float64[]
        for t in (phi+delta,phi-delta)
            if enforce_limits
                lo,hi=g.motor_limits[i,:]
                kmin=ceil(Int,(lo-t-1e-12)/(2pi)); kmax=floor(Int,(hi-t+1e-12)/(2pi))
                append!(candidates,(t+2pi*k for k in kmin:kmax))
            else
                push!(candidates,seed[i]+wrap(t-seed[i]))
            end
        end
        isempty(candidates) && throw(DomainError(q,"closure exists outside motor range"))
        m[i]=candidates[argmin(abs.(candidates.-seed[i]))]
    end
    m
end

"Analytic constraint derivatives; no finite differencing in production mapping."
function constraint_jacobians(g,q,m)
    p=anchors(g,q); c=crank_tips(g,m); d=c-p
    jq=zeros(2,2); jm=zeros(2,2)
    pitch_axis=[0.0,1,0]; roll_axis=ry(q[1])*[1.0,0,0]
    roll_origin=g.pitch_origin+ry(q[1])*g.roll_offset
    motor_axis=g.crank_rotation*[1.0,0,0]
    for i in 1:2
        jq[i,1]=-dot(d[:,i],cross(pitch_axis,p[:,i]-g.pitch_origin))
        jq[i,2]=-dot(d[:,i],cross(roll_axis,p[:,i]-roll_origin))
        jm[i,i]=dot(d[:,i],cross(motor_axis,c[:,i]-g.motors[:,i]))
    end
    jq,jm
end
"J = ∂motor/∂ankle. Checks closure and singularity before solving."
function transmission(g,q,m=inverse_kinematics(g,q); tolerance=1e-8)
    isfinite(tolerance) && tolerance > 0 || throw(ArgumentError("tolerance must be finite and positive"))
    maximum(abs,residual(g,q,m)) <= tolerance || throw(ArgumentError("state is not closed"))
    jq,jm=constraint_jacobians(g,q,m)
    minimum(abs,diag(jm)) > 1e-10 || throw(DomainError(m,"crank near singularity"))
    -(jm\jq)
end
motor_velocity(g,q,v) = transmission(g,q)*v
ankle_torque(g,q,tau) = transmission(g,q)'*tau
reflected_inertia(g,q; armature=0.00360972) = armature*(transmission(g,q)'*transmission(g,q))

"Local forward solution by damped Newton; branch depends on seed. No global uniqueness claim."
function forward_kinematics(g,m; seed=[0.0,0.0], tolerance=1e-10, iterations=50)
    checkpair(m); checkpair(seed)
    isfinite(tolerance) && tolerance > 0 || throw(ArgumentError("tolerance must be finite and positive"))
    iterations isa Integer && iterations >= 0 || throw(ArgumentError("iterations must be a nonnegative integer"))
    q=Float64.(seed)
    # Check the initial state and every accepted step, including the final one.
    for attempt in 0:iterations
        r=residual(g,q,m)
        maximum(abs,r) < tolerance && return q
        attempt == iterations && break
        jq,_=constraint_jacobians(g,q,m)
        # derivatives of length, rather than squared length
        jac=Diagonal(1 ./ (g.lengths+r))*jq
        minimum(svdvals(jac)) > 1e-12 || throw(DomainError(q,"forward Jacobian singular"))
        step=jac\r; accepted=false
        for alpha in (1.0,0.5,0.25,0.125,0.0625,0.03125,0.015625)
            trial=q-alpha*step
            if norm(residual(g,trial,m)) < norm(r)
                q=trial; accepted=true; break
            end
        end
        accepted || throw(ErrorException("forward solve line search failed"))
    end
    throw(ErrorException("forward solve did not converge"))
end
"Measured fitted mechanical stop polygon, not a collision-free or safety envelope."
function mechanical_limits(q)
    checkpair(q); p,r=q
    abs(r)<=0.2618 && 0.2618*(p+abs(r))<=0.13708 && -0.2618*p+0.14967*abs(r)<=0.22846
end

"""
    analyze_trajectory(g, times, angles; ankle_velocities=nothing,
                       include_transmission=true, seed=[0.0,0.0],
                       max_motor_step=Inf, singularity_tolerance=1e-8)

Analyze sampled ankle motion. `angles` and optional `ankle_velocities` have
shape (2, N), with [pitch, roll] in each column. Times must increase strictly.
Velocity outputs are `J * ankle_velocities[:,i]`, never estimates across frames.

Each successful frame seeds the next IK. Any failed frame resets the next seed
to the original seed, recorded by `diagnostics[i].seed_source == :restart`.
Finite motor positions can still violate limits or have a singular transmission;
check `valid` and the diagnostic flags before consuming them. An unreachable
frame has NaN motor positions. Unavailable Jacobians and velocities are NaN.

`max_motor_step` optionally rejects an adjacent motor jump in radians.
Nearest-seed IK by itself does not prove continuous motion between samples.
Mechanical-limit diagnostics use the measured G1 stop polygon.
"""
function analyze_trajectory(g::Geometry, times::AbstractVector, angles::AbstractMatrix;
                            ankle_velocities=nothing, include_transmission::Bool=true,
                            seed=[0.0,0.0], max_motor_step::Real=Inf,
                            singularity_tolerance::Real=1e-8)
    n=length(times)
    n > 0 || throw(ArgumentError("trajectory must contain at least one frame"))
    size(angles)==(2,n) || throw(ArgumentError("angles must have shape (2, N), one frame per column"))
    finite_real(x)=x isa Real && !(x isa Bool) && isfinite(x)
    all(finite_real,times) && all(finite_real,angles) ||
        throw(ArgumentError("times and angles must contain finite non-Boolean real values"))
    length(seed)==2 && all(finite_real,seed) ||
        throw(ArgumentError("seed must contain two finite real angles"))
    t=Float64.(times); q=Float64.(angles); initial_seed=Float64.(seed)
    all(isfinite,t) && all(isfinite,q) && all(isfinite,initial_seed) ||
        throw(ArgumentError("trajectory inputs must remain finite in Float64"))
    all(i -> t[i] > t[i-1], 2:n) ||
        throw(ArgumentError("times must increase strictly in Float64"))
    (!(max_motor_step isa Bool) && max_motor_step > 0 && !isnan(max_motor_step)) ||
        throw(ArgumentError("max_motor_step must be positive, optionally Inf"))
    !(singularity_tolerance isa Bool) && isfinite(singularity_tolerance) && 0 < singularity_tolerance < 1 ||
        throw(ArgumentError("singularity_tolerance must be finite and in (0,1)"))
    velocities=nothing
    if ankle_velocities !== nothing
        ankle_velocities isa AbstractMatrix && size(ankle_velocities)==(2,n) ||
            throw(ArgumentError("ankle_velocities must have shape (2, N)"))
        all(finite_real,ankle_velocities) ||
            throw(ArgumentError("ankle_velocities must contain finite real values"))
        velocities=Float64.(ankle_velocities)
        all(isfinite,velocities) || throw(ArgumentError("velocities must remain finite in Float64"))
    end

    motors=fill(NaN,2,n); rod_errors=fill(NaN,2,n)
    motor_velocities=velocities===nothing ? nothing : fill(NaN,2,n)
    jacobians=include_transmission ? fill(NaN,2,2,n) : nothing
    valid=falses(n); diagnostics=NamedTuple[]
    previous=nothing
    for i in 1:n
        posture=q[:,i]
        source=previous===nothing ? (i==1 ? :initial : :restart) : :previous
        ik_seed=previous===nothing ? initial_seed : previous
        status=:ok; message=""; m=nothing; motor_ok=missing
        mechanical_ok=mechanical_limits(posture)
        condition=NaN; change=NaN
        try
            m=inverse_kinematics(g,posture;seed=ik_seed)
        catch error
            error isa DomainError || rethrow()
            # An unconstrained closed solution distinguishes motor range from
            # geometric reachability. Keep it for inspection, never as a seed.
            try
                m=inverse_kinematics(g,posture;seed=ik_seed,enforce_limits=false)
                status=:motor_limit
            catch second
                second isa DomainError || rethrow()
                status=:unreachable
            end
            message=sprint(showerror,error)
        end
        if m !== nothing
            motors[:,i]=m
            rod_errors[:,i]=residual(g,posture,m)
            motor_ok=all(k -> g.motor_limits[k,1]-1e-12 <= m[k] <= g.motor_limits[k,2]+1e-12,1:2)
            previous!==nothing && (change=maximum(abs,m-previous))
            if !all(isfinite,rod_errors[:,i]) || maximum(abs,rod_errors[:,i]) > 1e-8
                status=:closure_error; message="rod closure exceeds 1e-8 m"
            end
            if status==:ok
                try
                    j=transmission(g,posture,m)
                    values=all(isfinite,j) ? svdvals(j) : [Inf,0.0]
                    condition=values[end] > 0 ? values[1]/values[end] : Inf
                    if !all(isfinite,j) || values[end] <= singularity_tolerance*values[1]
                        status=:singular; message="ankle transmission is singular or ill-conditioned"
                    else
                        include_transmission && (jacobians[:,:,i]=j)
                        if velocities!==nothing
                            mapped=j*velocities[:,i]
                            if all(isfinite,mapped)
                                motor_velocities[:,i]=mapped
                            else
                                status=:velocity_overflow; message="mapped motor velocity is not finite"
                            end
                        end
                    end
                catch error
                    error isa DomainError || rethrow()
                    status=:singular; condition=Inf; message=sprint(showerror,error)
                end
            end
            if status==:ok && previous!==nothing && change > max_motor_step
                status=:branch_jump; message="adjacent motor change exceeds max_motor_step"
            end
            if status==:ok && !mechanical_ok
                status=:mechanical_limit; message="posture is outside the measured G1 stop polygon"
            end
        end
        valid[i]=status==:ok
        # Never carry a seed across an invalid sample or report motion data
        # as available for a frame rejected by a later check.
        if valid[i]
            previous=copy(m)
        else
            previous=nothing
            include_transmission && (jacobians[:,:,i].=NaN)
            velocities!==nothing && (motor_velocities[:,i].=NaN)
        end
        push!(diagnostics,(status=status,message=message,seed_source=source,
                           motor_limits_ok=motor_ok,mechanical_limits_ok=mechanical_ok,
                           motor_change=change,transmission_condition=condition))
    end
    return (times=t,ankle_positions=q,motor_positions=motors,rod_errors=rod_errors,
            motor_velocities=motor_velocities,transmissions=jacobians,
            valid=valid,diagnostics=diagnostics)
end

"Dependency-free projected mechanism view; units in metres, no proprietary mesh assets."
function svg_view(g,q; motors=inverse_kinematics(g,q), width=680,height=480)
    p=anchors(g,q); c=crank_tips(g,motors)
    project(v)=(width/2+850*(v[1]+0.8v[2]), 25-1100v[3])
    io=IOBuffer(); print(io,"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 $width $height' role='img' aria-label='G1 parallel ankle linkage'><rect width='100%' height='100%' fill='#111827'/>")
    function line(a,b,color,w=4)
        x,y=project(a); u,v=project(b)
        print(io,"<line x1='$x' y1='$y' x2='$u' y2='$v' stroke='$color' stroke-width='$w'/>")
    end
    line([0.,0,0],g.pitch_origin,"#94a3b8",7)
    foot= g.pitch_origin .+ ry(q[1])*(g.roll_offset .+ rx(q[2])*[-0.05 0.10 0.10 -0.05 -0.05; -0.035 -0.035 0.035 0.035 -0.035; 0 0 0 0 0])
    for j in 1:4; line(foot[:,j],foot[:,j+1],"#60a5fa"); end
    for (i,col) in enumerate(("#fb7185","#34d399"))
        line(g.motors[:,i],c[:,i],col,7); line(c[:,i],p[:,i],col,3)
        for point in (g.motors[:,i],c[:,i],p[:,i])
            x,y=project(point); print(io,"<circle cx='$x' cy='$y' r='5' fill='$col'/>")
        end
    end
    print(io,"<text x='18' y='28' fill='#f8fafc' font-size='17'>G1 left ankle · A / B push rods</text><text x='18' y='455' fill='#94a3b8' font-size='13'>Projected kinematic schematic, not a CAD render or dynamics simulation</text></svg>")
    String(take!(io))
end
end
