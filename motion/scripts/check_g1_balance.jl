#!/usr/bin/env julia
# Reconstruct the standing controller from the G1 rigid body model.
# julia --project=motion motion/scripts/check_g1_balance.jl G1.xml > balance.json
module CheckG1Balance

using MotionControl, LinearAlgebra, JSON3, SHA
const NE = NablaEngine
const HZ = 60
const Q = [40.,12,15,20,0.1,0.05,0.05,0.05]
const R = [30.,40,10,30]

function geometry(model)
    ids = Dict(name=>i for (i,name) in enumerate(model.joint_names))
    pair(part) = [ids["$(side)_$(part)_joint"] for side in ("left","right")]
    # Map four common targets to paired hip, knee, ankle and single waist.
    groups = (pair("hip_pitch"),pair("knee"),pair("ankle_pitch"),[ids["waist_pitch_joint"]])
    U = zeros(29,4)
    for (i,joints) in enumerate(groups)
        U[joints,i] .= 1
    end
    feet = model.task.skeleton.joint_bodies[pair("ankle_roll")]
    x = Float64.(SuperMimic.state(NE.Env(model)))
    return (; model,x,U,feet,pair)
end

# Equal vertical forces act at the COM's fore-aft coordinate and at each
# ankle's lateral coordinate. This approximates double support in the plane.
function offsets(g,x)
    d = NE.dynamics(g.model,x)
    com = NE.centroidal(d,x[37:end])
    tau = copy(d.bias)
    for b in g.feet
        foot = NE.point_kinematics(d.frames,b,zeros(3)).position
        world = [com.position[1],foot[2],0.]
        point = d.frames.bodies[b].rotation' * (world - foot)
        J = NE.point_kinematics(d.frames,b,point).jacobian
        tau .+= J' * (0.5 * com.mass * g.model.gravity)
    end
    return tau[7:end] ./ g.model.stiffness
end

# Generalized coordinates are pelvis pitch, common hip and knee flexion,
# and waist pitch. Close the chain by preserving foot pitch and position.
function reduced(g,q,target)
    x = copy(g.x)
    x[4:7] .= [cos(q[1]/2),0.,sin(q[1]/2),0.]
    x[8:36] .+= g.U * [q[2],q[3],-sum(q[1:3]),q[4]]
    d = NE.dynamics(g.model,x)
    T = zeros(35,4)
    T[5,1] = 1
    T[7:end,:] .= g.U * [0 1 0 0; 0 0 1 0; -1 -1 -1 0; 0 0 0 1]
    J = NE.point_kinematics(d.frames,first(g.feet),zeros(3)).jacobian
    T[1:3,:] .= -(J*T)
    joints = T[7:end,:]
    elastic = g.model.stiffness .* (x[8:36] - target)
    return (; inertia=T'*d.mass*T, damping=joints'*(g.model.damping .* joints),
            stiffness=joints'*(g.model.stiffness .* g.U),
            load=T'*d.bias + joints'*elastic)
end

function design(g,bias)
    target = g.x[8:36] + bias
    d = reduced(g,zeros(4),target)
    # Linearize the gravity and servo loads, including changing moment arms.
    h = 1e-5
    derivative(e) = (reduced(g,h*e,target).load - reduced(g,-h*e,target).load)/(2h)
    C = stack(derivative(e) for e in eachcol(Matrix{Float64}(I,4,4)))
    generator = zeros(12,12)
    generator[1:4,5:8] .= Matrix{Float64}(I,4,4)
    generator[5:8,:] .= d.inertia \ hcat(-C,-d.damping,d.stiffness)
    sampled = exp(generator/HZ)
    A, B = sampled[1:8,1:8], sampled[1:8,9:12]
    # Infinite-horizon discrete LQR with piecewise constant controls.
    P = Matrix(Diagonal(Q))
    for iteration in 1:10000
        K = -(Diagonal(R) + B'*P*B) \ (B'*P*A)
        next = Diagonal(Q) + A'*P*(A + B*K)
        delta = maximum(abs,next-P)
        if delta < 1e-10
            radius = maximum(abs,eigvals(A + B*K))
            return (; K,radius,iteration,delta,h)
        end
        P = (next+next')/2
    end
    error("Riccati iteration did not converge")
end

function check(xml)
    g = geometry(NE.load_g1(xml;dt=1f0/HZ))
    head = Mimic.G1Balance(g.model.task,g.model.joint_names)
    bias = offsets(g,g.x)
    (; K,radius,iteration,delta,h) = design(g,bias)
    # A secant across the arm range approximates the effect on support
    # torques. The controller receives shoulder displacement, not a clock.
    shoulder_delta, elbow_delta = -0.62, -0.35
    slope = zeros(29,29)
    for i in 1:2
        x = copy(g.x)
        shoulder = g.pair("shoulder_pitch")[i]
        x[7+shoulder] += shoulder_delta
        x[7+g.pair("elbow")[i]] += elbow_delta
        slope[:,shoulder] .= (offsets(g,x) - bias)/shoulder_delta
    end
    lead = g.model.damping ./ g.model.stiffness .- 0.5/HZ
    # Map state features to reduced displacements and rates.
    S = zeros(8,68)
    S[1,2] = S[5,9] = 1
    mean_map = pinv(g.U[:,[1,2,4]])
    S[2:4,11:39] .= S[6:8,40:68] .= mean_map
    expected = g.U*K*S
    lateral = zeros(68)
    lateral[3],lateral[6] = 1,0.6
    lateral[10 .+ g.pair("hip_roll")] .= -0.5
    expected[g.pair("hip_roll"),:] .= lateral'
    expected[g.pair("ankle_roll"),:] .= -0.6 .* lateral'
    function metric(name,error,limit)
        max_abs = maximum(abs,error)
        return (; name,max_abs,limit,passed=max_abs<=limit)
    end
    # Check retained entries and also bound the discarded small torques.
    B, F = head.bias, head.feedforward[:,1:29]
    metrics = [metric("feedback",head.feedback-expected,5.1e-4),
        metric("gravity_retained",(B-bias) .* (B .!= 0),1e-4),
        metric("gravity_omitted",bias .* (B .== 0),0.003),
        metric("arm_retained",(F-slope) .* (F .!= 0),5e-4),
        metric("arm_omitted",slope .* (F .== 0),0.013),
        metric("velocity_lead",head.feedforward[:,30:end]-Diagonal(lead),1e-7)]
    provenance = (; model="mjlab 1.6.2 G1", xml_sha256=bytes2hex(open(sha256,xml)),
        julia=string(VERSION), reference="left and right training arms only",
        support="equal vertical loads at COM x and ankle y; fixed soles for pitch LQR",
        empirical="Q, R, bilateral symmetry, omitted small terms, lateral gains, half-tick lead adjustment and correction cap",
        shoulder_delta,elbow_delta, lateral=(sway=1.,velocity=0.6,ankle=-0.6),cap_rad=0.4)
    lqr = (; hz=HZ,Q,R,linearization_step=h,iteration,delta,spectral_radius=radius,
        coordinates=["pelvis_pitch","hip_pitch","knee","waist_pitch"],
        targets=["hip_pitch","knee","ankle_pitch","waist_pitch"],
        gain_rows=collect(eachrow(K)))
    return (; provenance,lqr,metrics,passed=radius<1 && all(m.passed for m in metrics))
end

function main(args)
    length(args)==1 || error("usage: check_g1_balance.jl G1.xml")
    report = check(only(args))
    println(JSON3.write(report))
    report.passed || error("G1 standing feedback verification failed")
end
abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
