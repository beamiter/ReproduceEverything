#!/usr/bin/env julia
# julia --project=motion motion/scripts/nabla_demo.jl
# Optimize an open-loop reach with a two-link arm on a free-standing base.
using MotionControl, LinearAlgebra, ForwardDiff, JSON3
const NE = MotionControl.NablaEngine
const SM = MotionControl.SuperMimic

box_inertia(m, x, y, z) = Diagonal((m/12) .* [y^2+z^2, x^2+z^2, x^2+y^2])

function arm()
    # Each link points along local +z. Hinges rotate about local +y.
    tree = SM.DifferentiableSkeleton(parents=[0,1,2], joint_bodies=[2,3],
        body_positions=[0 0 0; 0 0 0; 0 0.05 0.40],
        body_quaternions=[1 1 1; 0 0 0; 0 0 0; 0 0 0],
        joint_positions=zeros(3,2), joint_axes=[0 0; 1 1; 0 0])
    task = SM.GenCoordTask(2; skeleton=tree, dt=0.03f0, decimation=3,
        joint_lower=[-1.5,-1.5], joint_upper=[1.5,1.5])
    inertia = cat(box_inertia(10,0.5,0.4,0.1), box_inertia(1,0.04,0.04,0.4),
                  box_inertia(0.75,0.04,0.04,0.3); dims=3)
    contacts = [NE.ContactPoint(1,[x,y,-0.05]) for x in (-0.25,0.25) for y in (-0.2,0.2)]
    return NE.Model(task; mass=[10,1,0.75], com=[0 0 0; 0 0 0; 0 0.2 0.15],
        inertia, contacts, armature=[0.012,0.005], stiffness=[42,17],
        damping=[4,0.8], effort_limit=[20,8])
end

function tip(model, x)
    frames = NE.dynamics(model, x).frames
    return NE.point_kinematics(frames, 3, [0.,0.,0.3]).position
end

function rollout(model, start, targets)
    states = [start]
    for u in eachcol(targets)
        push!(states, NE.transition(model, last(states), u))
    end
    return states
end

function backward(model, states, targets, loss)
    # The terminal cost seeds the state cotangent. Each step yields one
    # control gradient and the state cotangent for the preceding step.
    dx = ForwardDiff.gradient(loss, last(states))
    gradient = similar(targets)
    for k in reverse(axes(targets,2))
        dx, du = NE.step_vjp(model, states[k], targets[:,k], dx)
        gradient[:,k] .= du
    end
    return gradient
end

function main()
    model = arm()
    # Root position, unit wxyz, hinge angles, then eight velocities at rest.
    start = [0.,0.,0.05, 1.,0.,0.,0., 0.1,0.5, zeros(8)...]
    targets = repeat(start[8:9], 1, 8)
    goal = [0.43,0.,0.61]
    loss(x) = sum(abs2, tip(model,x) - goal) / 2
    simulate(u) = rollout(model, start, u)
    states = simulate(targets)
    baseline = tip(model, last(states))
    history = [loss(last(states))]
    grad = backward(model, states, targets, loss)

    # Independently check the derivative across the full control horizon.
    h = 1e-5
    direction = normalize(grad)
    cost(t) = loss(last(simulate(targets + t * direction)))
    slope = (cost(h) - cost(-h)) / (2h)
    @assert isapprox(slope, norm(grad); rtol=1e-5, atol=1e-8)
    initial_gradient_norm = norm(grad)

    for iteration in 1:12
        iteration > 1 && (grad = backward(model, states, targets, loss))
        # Only accept actual improvements on a fresh forward simulation.
        previous = last(history)
        for scale in (16.,8.,4.,2.,1.,0.5,0.25,0.125)
            candidate = targets - scale * grad
            trial = simulate(candidate)
            value = loss(last(trial))
            if value < previous
                targets, states = candidate, trial
                push!(history, value)
                break
            end
        end
        last(history) == previous && break
    end
    @assert last(history) < 0.1 * first(history)
    path = [tip(model,x) for x in states]  # Includes the initial endpoint.
    println(JSON3.write((; steps=size(targets,2), dt_s=model.task.dt, goal_m=goal,
        baseline_tip_m=baseline, optimized_tip_m=last(path), optimized_path_m=path,
        initial_distance_m=norm(baseline - goal), final_distance_m=norm(last(path) - goal),
        initial_gradient_norm, finite_difference_slope=slope, loss_history=history,
        targets_rad=collect(eachcol(targets)))))
end

main()
