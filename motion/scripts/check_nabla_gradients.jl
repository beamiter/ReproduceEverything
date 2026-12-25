#!/usr/bin/env julia
module CheckNablaGradients

using MotionControl, LinearAlgebra, StaticArrays, JSON3, Random, SHA
const NE = NablaEngine
const DIRECTIONS = ("height", "state1", "state2", "target1", "target2", "mixed")
const STEPS = (1e-6, 1e-7)
const ATOL, RTOL = 1e-7, 1e-5

function setup(model, kind, rng)
    n = model.task.joints
    # Asymmetric poses avoid exact ties between foot samples.
    q = Float64.(model.task.neutral_position) + 0.002randn(rng,n)
    rotation = normalize([1., 0.002randn(rng), 0.002randn(rng), 0.055randn(rng)])
    linear = kind == "slide" ? [1.72,-1.09,-0.39] : [0.023,-0.016,-0.94]
    x = vcat([0.032,-0.017,0.8], rotation, q, linear, 0.015randn(rng,3), 0.025randn(rng,n))
    frames = NE.dynamics(model,x).frames
    gap(p) = NE.point_kinematics(frames,p.body,p.point).position[3] - p.radius - model.contact.ground
    initial_gap = kind == "air" ? 0.15 : kind == "slide" ? -0.0019 : 0.0027
    x[3] += initial_gap - minimum(gap,model.contacts)
    return x, q + 0.009randn(rng,n), initial_gap
end

# Replay the impulse sweeps to record which points support load and whether
# they stick or slide. The chosen trials avoid motor and joint saturation.
function inspect_tick(model, state, u, next)
    n, cfg = model.task.joints, model.contact
    h = Float64(model.task.dt) / model.task.decimation
    x = copy(state)
    normalize!(view(x,4:7))
    (; mass, bias, frames) = NE.dynamics(model,x)
    tau = model.stiffness .* (u - x[8:7+n]) - model.damping .* x[14+n:end]
    all(abs.(tau) .< model.effort_limit) || error("unexpected motor saturation")
    force = -bias
    force[7:end] .+= tau
    B = NE._inverse_mass(mass)
    free = x[n+8:end] + h * (B*force)
    contacts = NE._ground_contacts(model,frames,free,B,h)
    lower, upper = NE._hinge_bounds(model,x,h,Float64)

    # Record point IDs with negative sign for existing penetration. Append
    # the contact regime (unloaded, sticking, on the disk) at every sweep.
    signature = Int[]
    for (id,p) in pairs(model.contacts)
        point = NE.point_motion(frames,p.body,p.point,free)
        g = point.position[3] - cfg.ground - p.radius
        if g <= 0 || g + h * point.velocity[3] <= 0
            push!(signature, g < 0 ? -id : id)
        end
    end
    length(signature) == length(contacts) || error("contact candidate mismatch")
    push!(signature, 0)
    v = copy(free)
    impulses = zeros(SVector{3,Float64},length(contacts))
    for _ in 1:cfg.iterations
        for (i,c) in pairs(contacts)
            a = NE._contact_sweep!(v,c,impulses[i],cfg.friction,cfg.cfm)
            impulses[i] = a
            cap = cfg.friction * a[3]
            tangent = hypot(a[1],a[2])
            a[3] >= 0 && tangent <= cap+1e-12 || error("invalid Coulomb impulse")
            push!(signature, a[3] == 0 ? 0 : tangent >= cap*(1-1e-12) ? 2 : 1)
        end
        all(lower .< v[7:end] .< upper) || error("unexpected joint stop")
    end

    # Compare against the actual transition and its change in total momentum.
    isapprox(v,next[n+8:end]; atol=1e-12, rtol=1e-12) || error("contact replay mismatch")
    net = sum(impulses; init=zero(SVector{3,Float64}))
    balance_error = norm((mass*(next[n+8:end]-free))[1:3] - net)
    balance_error < 1e-10 || error("linear momentum balance failed")
    loaded = findall(a -> a[3] > 1e-8, impulses)
    slips = Float64[]
    for i in loaded
        a = impulses[i]
        vt = (contacts[i].jacobian*v)[1:2]
        if hypot(a[1],a[2]) >= (1-1e-10)*cfg.friction*a[3] && dot(a[1:2],vt) < 0 && norm(vt) > 1e-4
            push!(slips,norm(vt))
        end
    end
    return signature, (; candidates=length(contacts), loaded=length(loaded), sliding=length(slips),
        max_slip_m_s=maximum(slips; init=0.0), net_impulse_N_s=net, balance_error)
end

function inspect_step(model,x,u)
    tape = Vector{Float64}[]
    y = NE._rollout(model,x,u,tape)
    push!(tape,y)
    rows = [inspect_tick(model,tape[i],u,tape[i+1]) for i in 1:model.task.decimation]
    return y, first.(rows), last.(rows)
end

function check(model,kind,seed,details)
    rng = MersenneTwister(seed)
    x,u,initial_gap = setup(model,kind,rng)
    y,branches,ticks = inspect_step(model,x,u)
    y == NE.transition(model,x,u) || error("taped transition mismatch")
    nx,nu = length(x),length(u)
    checks, norms = NamedTuple[], NamedTuple[]
    for trial in 1:2
        bar = normalize(randn(rng,nx))
        gx,gu = NE.step_vjp(model,x,u,bar)
        push!(norms,(; trial,state=norm(gx),target=norm(gu)))
        for direction in DIRECTIONS
            dx = startswith(direction,"target") ? zeros(nx) : normalize(randn(rng,nx))
            du = startswith(direction,"target") || direction == "mixed" ? normalize(randn(rng,nu)) : zeros(nu)
            if direction == "height"
                fill!(dx,0.0)
                dx[3] = 1
            end
            # Compare the VJP contraction with centered differences of the
            # full four-tick map. A change of contact regime fails the check.
            ad = dot(gx,dx) + dot(gu,du)
            for step in STEPS
                plus,bp,_ = inspect_step(model,x+step*dx,u+step*du)
                minus,bm,_ = inspect_step(model,x-step*dx,u-step*du)
                fd = dot(bar,plus-minus) / (2step)
                scale = max(abs(ad),abs(fd))
                absolute = abs(ad-fd)
                relative = absolute/max(scale,1e-12)
                stable = bp == bm == branches
                passed = stable && absolute <= ATOL + RTOL*scale
                push!(checks,(; trial,direction,step,ad,fd,absolute,relative,stable,passed))
            end
        end
    end
    physical = kind == "air" ? all(t -> t.candidates == 0,ticks) :
               kind == "land" ? any(t -> t.loaded >= 2,ticks) :
               any(t -> t.sliding > 0 && t.max_slip_m_s > 0.2,ticks)
    summary = (; kind,seed,initial_gap,cotangents=length(norms),
        directions=length(norms)*length(DIRECTIONS), comparisons=length(checks),
        max_absolute=maximum(c.absolute for c in checks), max_relative=maximum(c.relative for c in checks),
        candidates=[t.candidates for t in ticks], loaded=[t.loaded for t in ticks],
        sliding=[t.sliding for t in ticks], max_slip_m_s=maximum(t.max_slip_m_s for t in ticks),
        max_balance_error_N_s=maximum(t.balance_error for t in ticks),
        physical, stable=all(c.stable for c in checks), passed=physical && all(c.passed for c in checks))
    return details ? (; summary...,ticks,norms,checks) : summary
end

function main(args)
    files = filter(!=("--details"),args)
    length(files) == 1 && length(args) <= 2 && !startswith(only(files),"--") ||
        error("usage: check_nabla_gradients.jl [--details] G1_XML")
    xml = only(files)
    BLAS.set_num_threads(1)
    model = NE.load_g1(xml)
    model.task.decimation == 4 || error("expected four physics ticks per control step")
    cases = [check(model,name,seed,"--details" in args) for (name,seed) in zip(("air","land","slide"),218:220)]
    result = (; julia=string(VERSION),xml_sha256=bytes2hex(open(sha256,xml)),
        dt=model.task.dt,decimation=model.task.decimation,contact_points=length(model.contacts),
        atol=ATOL,rtol=RTOL,steps=STEPS,directions_per_cotangent=DIRECTIONS,
        comparisons=sum(c.comparisons for c in cases),cases,passed=all(c.passed for c in cases))
    JSON3.pretty(stdout,result)
    println()
    result.passed || error("G1 VJP verification failed")
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
