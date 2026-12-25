#!/usr/bin/env julia
# Optional independent reference check. Only the verification step needs MuJoCo.
module CheckNablaPhysics

using MotionControl, LinearAlgebra, JSON3, SHA
const SM = SuperMimic
const NE = NablaEngine

function compare_dynamics(model, xml)
    python = get(ENV,"PYTHON","python3")
    script = joinpath(@__DIR__,"nabla_mujoco_reference.py")
    errors = zeros(6)
    labels = ["M", "bias", "position", "jacobian", "point_velocity", "armature"]
    thresholds = [1e-6, 5e-5, 2e-7, 2e-7, 2e-6, 1e-15]
    x = zeros(71)
    let io = IOBuffer(read(`$python $script $xml`))
        getarray(shape...) = read!(io, Array{Float64}(undef, shape...))
        n = Int(read(io, Float64))
        @assert n == 32
        errors[6] = maximum(abs, model.armature - getarray(29))
        for i in 1:n
            read!(io,x)
            state = NE.dynamics(model,x)
            @assert issymmetric(state.mass) && isposdef(state.mass)
            errors[1] = max(errors[1], maximum(abs, state.mass - getarray(35,35)))
            errors[2] = max(errors[2], maximum(abs, state.bias - getarray(35)))
            for body in eachindex(model.mass)
                point, pos, J = getarray(3), getarray(3), getarray(3,35)
                velocity = view(x,37:71)
                k = NE.point_kinematics(state.frames,body,point)
                p = NE.point_motion(state.frames,body,point,velocity)
                errors[3] = max(errors[3], maximum(abs, k.position - pos))
                errors[4] = max(errors[4], maximum(abs, k.jacobian - J))
                errors[5] = max(errors[5], maximum(abs, p.velocity - J * velocity))
            end
        end
        @assert eof(io)
    end
    metrics = [(name=labels[i], max_abs=errors[i], tolerance=thresholds[i]) for i in eachindex(errors)]
    return (; seed=258021, states=32, points=32*length(model.mass), metrics, passed=all(errors .<= thresholds))
end

function min_gap(model, x)
    y = Float64.(x)
    normalize!(view(y,4:7))
    d = NE.dynamics(model,y)
    return minimum(model.contacts) do c
        NE.point_kinematics(d.frames,c.body,c.point).position[3] - c.radius - model.contact.ground
    end
end

function errors(native, reference)
    a, b = Float64.(native), Float64.(reference)
    qa, qb = normalize(a[4:7]), normalize(b[4:7])
    angle = 4asin(clamp(min(norm(qa-qb),norm(qa+qb))/2,0,1))
    diff = a - b
    return (root_position_m=maximum(abs,diff[1:3]),
            root_orientation_rad=angle,
            joint_position_rad=maximum(abs,diff[8:36]),
            root_linear_velocity_m_per_s=maximum(abs,diff[37:39]),
            root_angular_velocity_rad_per_s=maximum(abs,diff[40:42]),
            joint_velocity_rad_per_s=maximum(abs,diff[43:71]))
end

function initial(model, lower_to_ground)
    j = 1:29
    x = Float32[0.15,-0.1,2.5,normalize([1.,0.012,-0.018,0.032])...,
        (model.task.neutral_position .+ 0.018sin.(1.4 .* j))...,
        0.09,-0.06,-0.12,0.21,-0.15,0.08,(0.04cos.(1.3 .* j))...]
    if lower_to_ground
        # Same state, shifted down so the lowest sample has 5 mm clearance.
        x[3] += 0.005 - min_gap(model, x)
    end
    return x
end

function run_case(model, native, reference, ground)
    x = initial(model, ground)
    na = SM.reset!(native,x)
    mj = SM.reset!(reference,x)
    reset_error = errors(na,mj)
    initial_clearance_m = min_gap(model,x)
    @assert initial_clearance_m > 0
    trajectory = NamedTuple[]
    for k in 1:10
        target = Float32.(model.task.neutral_position .+ 0.024sin.(0.7 .* (1:29) .+ 0.31k))
        na = SM.step!(native,target)
        mj = SM.step!(reference,target)
        @assert all(isfinite,na) && all(isfinite,mj)
        @assert SM.simulation_time(native) ≈ SM.simulation_time(reference)
        push!(trajectory,(error=errors(na,mj),
            native_clearance_m=min_gap(model,na), reference_clearance_m=min_gap(model,mj)))
    end
    worst = NamedTuple(key=>maximum(step.error[key] for step in trajectory) for key in keys(reset_error))
    low_native = minimum(step.native_clearance_m for step in trajectory)
    low_reference = minimum(step.reference_clearance_m for step in trajectory)
    return (; initial_clearance_m, reset_error, worst,
            min_native_clearance_m=low_native, min_reference_clearance_m=low_reference)
end

function main(args)
    length(args) == 1 || error("usage: check_nabla_physics.jl G1_XML")
    xml = only(args)
    BLAS.set_num_threads(1)
    model = NE.load_g1(xml)
    dynamics = compare_dynamics(model,xml)
    native = NE.Env(model)
    reference = SM.MuJoCoEnv(xml)
    try
        @assert native.joint_names == reference.joint_names
        @assert model.gravity == [0.,0.,-9.81]
        @assert model.stiffness == reference.stiffness && model.damping == reference.damping
        @assert model.effort_limit == reference.effort_limit
        @assert model.task.dt == reference.task.dt && model.task.decimation == reference.task.decimation
        @assert model.task.neutral_position == reference.task.neutral_position
        flight = run_case(model,native,reference,false)
        ground = run_case(model,native,reference,true)
        flight_tolerance = 1e-4
        passed = dynamics.passed && min(flight.min_native_clearance_m,flight.min_reference_clearance_m) > 1 &&
            maximum(values(flight.worst)) < flight_tolerance
        data = (; julia=string(VERSION), xml_sha256=bytes2hex(open(sha256,xml)),
            mujoco_library=basename(get(ENV,"MUJOCO_LIBRARY","libmujoco")), dynamics,
            control_dt_s=model.task.dt, decimation=model.task.decimation, control_steps=10,
            metric="Peak absolute component error, except root orientation uses the shortest relative rotation",
            clearance="Minimum gap to ground over native collision samples in each simulator's state",
            scope="Pass criteria cover unconstrained dynamics and open-loop flight. Landing is diagnostic only.",
            flight_tolerance, flight, ground, passed)
        JSON3.pretty(stdout,data)
        println()
        passed || error("G1 dynamics or free-flight comparison failed")
    finally
        close(reference)
        close(native)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
