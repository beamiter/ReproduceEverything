# Geometry source: Kevin Zakka and Qiayuan Liao, Closing the Loop (2026), Apache-2.0.
# See ../assets/NOTICE. Julia solver and SVG renderer are independently implemented.
module ParallelAnkle
using LinearAlgebra
export Geometry, g1_geometry, anchors, crank_tips, residual, inverse_kinematics,
       forward_kinematics, transmission, motor_velocity, motor_acceleration, ankle_torque,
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
    length(x)==2 && all(z -> z isa Real && !(z isa Bool) && isfinite(z),x) ||
        throw(ArgumentError("expected two finite real values"))
end
include("kinematics.jl")
motor_velocity(g,q,v) = transmission(g,q)*v
ankle_torque(g,q,tau) = transmission(g,q)'*tau
reflected_inertia(g,q; armature=0.00360972) = armature*(transmission(g,q)'*transmission(g,q))

"Local forward solution by damped Newton; branch depends on seed. No global uniqueness claim."
function forward_kinematics(g,m; seed=[0.0,0.0], tolerance=1e-10, iterations=50)
    checkpair(m); checkpair(seed)
    isfinite(tolerance) && tolerance > 0 || throw(ArgumentError("tolerance must be finite and positive"))
    iterations isa Integer && !(iterations isa Bool) && iterations >= 0 || throw(ArgumentError("iterations must be a nonnegative integer"))
    q=Float64[seed[1],seed[2]]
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
# Each face is a pitch/roll half-space a*p + b*r ≤ bound. Keep the scalar
# check and the optional continuous trajectory check on the same polygon.
const MECHANICAL_STOPS = (
    (face=:roll_max, a=0., b=1., bound=0.2618),
    (face=:roll_min, a=0., b=-1., bound=0.2618),
    (face=:pitch_max_roll_positive, a=0.2618, b=0.2618, bound=0.13708),
    (face=:pitch_max_roll_negative, a=0.2618, b=-0.2618, bound=0.13708),
    (face=:pitch_min_roll_positive, a=-0.2618, b=0.14967, bound=0.22846),
    (face=:pitch_min_roll_negative, a=-0.2618, b=-0.14967, bound=0.22846),
)

"Measured fitted mechanical stop polygon, not a collision-free or safety envelope."
function mechanical_limits(q)
    checkpair(q); p,r=q
    all(f -> f.a*p + f.b*r <= f.bound, MECHANICAL_STOPS)
end

include("trajectory.jl")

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
