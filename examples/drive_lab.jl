"""Compare analytic and numerical rear-axle motion under a planned speed profile."""
module DriveLab

using LinearAlgebra: I, dot, mul!
using JuliaFun: bicycle_step, bicycle_step_jacobian, bicycle_rollout, bicycle_rollout_pullback,
                bicycle_rollout_pullback!, bicycle_velocity
include(joinpath(@__DIR__, "..", "traj", "traj_final.jl"))
using .JuliaFunTraj: PVA, JerkBasis, jerk_plan, motion_metrics, MotionMetricIndex, step_pva
include(joinpath(@__DIR__, "..", "diffusion", "diffusion_final.jl"))
using .JuliaFunDiffusion: adaptive_integrate_field
include("lab_export.jl")

const HZ = 40
const PERIODS = [1., 0.5, 0.25, 0.1, 0.05]
const BIASES = [-2., -1., -0.5, 0.5, 1., 2.] # degrees
const DELAYS = [1, 2, 3, 4] # full seconds before the bias becomes known
const MAX_TRIM = deg2rad(6.)
const MAX_CHANGE = deg2rad(3.)
const TRIM_GRID = π / 720 # quarter degree, in radians
const GAIN_TOL = 1e-10 # square metres
const MAX_EDITS = 32
const L = 2.7
const LOOKAHEADS = [L, 8.] # terminal heading comparison distances in metres
const START = (0., 0., 0.)
const PHASES = 8

# One second per phase. The speed is quadratic; steering stays fixed.
function route()
    plan = jerk_plan(JerkBasis(PHASES, Float64(PHASES)), [PVA(0,2,0)], [PVA(40,2,0)])
    return only(plan.trajectories)
end

function longitudinal(tr, phase, h)
    s = tr.knots[phase]
    return step_pva(s.p, s.v, s.a, tr.profile.jerks[phase], h)
end

# Use a single Euler slope throughout a step, including at display times
# between nodes. Neither the 40 Hz display nor a scrub changes the solution.
function euler(tr, angles, period)
    stride = round(Int, HZ*period)
    @assert HZ % stride == 0
    state = START
    path = [collect(state)]
    for (i, δ) in enumerate(angles), k in 0:stride:HZ-1
        _, v, _ = longitudinal(tr, i, k/HZ)
        slope = bicycle_velocity(state[3], δ, v; L)
        for j in 1:stride
            push!(path, collect(state .+ (j/HZ) .* slope))
        end
        state = Tuple(last(path))
    end
    return path
end

# Evaluate at display times with a constant steering offset. These are
# fresh circular arcs, independent of the linearized prediction.
function sampled_controls(tr, angles, offset)
    commands = Tuple{Float64,Float64,Float64}[]
    previous = first(tr.knots).p
    for (i, δ) in enumerate(angles), j in 1:HZ
        p = first(longitudinal(tr, i, j/HZ))
        push!(commands, (δ+offset, (p-previous)*HZ, 1/HZ))
        previous = p
    end
    return commands
end

offset_path(tr, angles, offset) =
    collect.(bicycle_rollout(START, sampled_controls(tr, angles, offset); L))

# Given a known constant bias, change the steering in just one phase. Two
# reverse passes give the columns of the endpoint position Jacobian for all
# phases. Solve each scalar bounded least-squares problem independently,
# then evaluate that candidate on the original nonlinear model.
function corrections(tr, controls, offset, goal)
    biased = [(δ+offset,v,dt) for (δ,v,dt) in controls]
    x = bicycle_rollout_pullback(START, biased, (1.,0.,0.); L)
    y = bicycle_rollout_pullback(START, biased, (0.,1.,0.); L)
    ex, ey = x.final[1]-goal[1], x.final[2]-goal[2]
    return map(eachindex(biased)) do i
        jx, jy = first(x.controls[i]), first(y.controls[i])
        norm2 = jx^2 + jy^2
        trim = iszero(norm2) ? 0. : clamp(-(ex*jx + ey*jy)/norm2, -MAX_TRIM, MAX_TRIM)
        trial = copy(biased)
        δ, v, dt = trial[i]
        trial[i] = (δ+trim, v, dt)
        path = bicycle_rollout(START, trial; L)
        error = hypot(last(path)[1]-goal[1], last(path)[2]-goal[2])
        # Store only the changed second. The rest of the biased path after
        # that phase undergoes the same rigid rotation and translation.
        arc = map(1:HZ) do k
            ds = first(longitudinal(tr, i, k/HZ)) - tr.knots[i].p
            collect(bicycle_step(path[i], δ+trim, ds, 1.; L))
        end
        (;trim, error, arc)
    end
end

# One turn command is shared by 40 samples. The cost is half the mean
# squared position error over the 320 post-step samples, in square metres.
function tracking_loss(path, reference)
    return sum(2:length(path)) do k
        (path[k][1]-reference[k][1])^2 + (path[k][2]-reference[k][2])^2
    end / (2 * (length(path)-1))
end

function track(commands, trims, reference)
    controls = [(δ+trims[cld(k,HZ)], v, dt) for (k,(δ,v,dt)) in enumerate(commands)]
    path = bicycle_rollout(START, controls; L)
    loss = tracking_loss(path, reference)
    return (;controls, path, loss)
end

# At equal origins two heading vectors of length d have chord length
# |2d sin(Δθ/2)|. The position RMS remains a separate physical measurement.
heading_error(trial, reference) = last(trial.path)[3] - last(reference)[3]

function tracking_cost(trial, reference, lookahead)
    chord = 2 * lookahead * sin(heading_error(trial, reference)/2)
    return trial.loss + chord^2/2
end

# Reuse one path buffer. Recompute every pose from the changed command
# onward with the original steering restored after that second.
function replacement!(path, trial, commands, i, trim, reference)
    for k in (i-1)*HZ+1:i*HZ
        δ, v, dt = commands[k]
        path[k+1] = bicycle_step(path[k], δ+trim, v, dt; L)
    end
    for k in i*HZ+1:length(commands)
        path[k+1] = bicycle_step(path[k], trial.controls[k]...; L)
    end
    return (;path, loss=tracking_loss(path, reference))
end

"""Search one second at a time in an already feasible schedule.

Keep other corrections fixed. The current value wins ties, then the
smaller grid value and the earlier start. A missing best start means
no candidate lowered the combined objective by more than GAIN_TOL.
"""
function suggest_trims(commands, trims, delay, reference;
                       lookahead=0., limited=false, trial=track(commands, trims, reference))
    original = tracking_cost(trial, reference, lookahead)
    path = similar(trial.path)
    choices = map(delay+1:PHASES) do i
        copyto!(path, 1, trial.path, 1, (i-1)*HZ+1)
        candidates = 1
        choice = (;trim=trims[i], loss=trial.loss, heading=heading_error(trial, reference),
                   cost=original)
        for q in -24:24
            trim = q * TRIM_GRID
            abs(trim-trims[i]) <= 1e-12 && continue
            if limited
                abs(trim-trims[i-1]) > MAX_CHANGE && continue
                i < PHASES && abs(trim-trims[i+1]) > MAX_CHANGE && continue
            end
            candidates += 1
            test = replacement!(path, trial, commands, i, trim, reference)
            cost = tracking_cost(test, reference, lookahead)
            if cost < choice.cost - GAIN_TOL
                choice = (;trim, loss=test.loss, heading=heading_error(test, reference), cost)
            end
        end
        return (;start=i-1, candidates, choice..., gain=original-choice.cost)
    end
    best, lowest = nothing, original
    for row in choices
        if row.cost < lowest - GAIN_TOL
            best, lowest = row.start, row.cost
        end
    end
    return (;choices, best)
end

"""Apply the best single edit repeatedly, always recomputing from the new schedule.

Record the initial schedule and every accepted change. Check the final
schedule too, so reaching the step cap is distinct from exhausting the grid.
"""
function improve_trims(commands, trims, delay, reference, max_steps;
                       lookahead=0., limited=false, trial=track(commands, trims, reference))
    max_steps isa Integer && !(max_steps isa Bool) && 1 <= max_steps <= MAX_EDITS ||
        throw(ArgumentError("expected 1 to $MAX_EDITS edits"))
    current = collect(Float64, trims)
    history = NamedTuple[]
    start = from = to = nothing
    cost, gain = tracking_cost(trial, reference, lookahead), 0.
    for step in 0:max_steps
        search = suggest_trims(commands, current, delay, reference; lookahead, limited, trial)
        status = isnothing(search.best) ? "stable" : step == max_steps ? "limit" : "continue"
        push!(history, (;step, status, start, from, to, rms=sqrt(2 * trial.loss),
                        heading=heading_error(trial, reference), cost, gain, trims=Tuple(current)))
        status == "continue" || break
        start = search.best
        from, to = current[start+1], search.choices[start-delay+1].trim
        current[start+1] = to
        trial = track(commands, current, reference)
        next = tracking_cost(trial, reference, lookahead)
        next < cost - GAIN_TOL || error("single edit did not reduce the objective")
        gain, cost = cost-next, next
    end
    return (;history, trims=current, trial)
end

function tracking_gradient(trial, reference, stages, buffer; lookahead=0.)
    n = length(trial.controls)
    for k in eachindex(reference)
        x,y,_ = trial.path[k]
        stages[k] = ((x-reference[k][1])/n, (y-reference[k][2])/n, 0.)
    end
    terminal = (0., 0., lookahead^2 * sin(heading_error(trial, reference)))
    result = bicycle_rollout_pullback!(buffer, START, trial.controls, terminal; L,
                                       stage_gradients=stages)
    gradient = zeros(PHASES)
    for (k, g) in enumerate(result.controls)
        gradient[cld(k,HZ)] += g[1]
    end
    return gradient
end

# Initialize BFGS with the Gauss–Newton matrix of the sampled positions.
# Each steering angle is held for HZ steps, so J has just eight columns.
function tracking_metric(trial; heading_scale=0.)
    n = length(trial.controls)
    J = Matrix{Float64}(undef, 2n, PHASES)
    D = zeros(3, PHASES)
    tmp = similar(D)
    for k in eachindex(trial.controls)
        (; A, B) = bicycle_step_jacobian(trial.path[k], trial.controls[k]...; L)
        mul!(tmp, A, D)
        @views tmp[:,cld(k,HZ)] .+= B[:,1]
        @views J[2k-1:2k,:] .= tmp[1:2,:]
        D, tmp = tmp, D
    end
    H = (J' * J) / n
    if !iszero(heading_scale)
        # The terminal residual occurs once, outside the position mean.
        row = heading_scale .* D[3,:]
        H .+= row * row'
    end
    return H
end

# Minimize g' * p + p' * H * p / 2 on the remaining steering intervals.
# Stop at the first bound, then solve again with that coordinate fixed.
function bounded_step(H, g, x, active)
    p = zeros(PHASES)
    free = collect(active)
    for _ in 1:4PHASES
        if !isempty(free)
            d = -(H[free,free] \ (g + H*p)[free])
            scale, hit = 1., 0
            for (j, i) in enumerate(free)
                iszero(d[j]) && continue
                limit = (copysign(MAX_TRIM, d[j]) - x[i] - p[i]) / d[j]
                if limit < scale
                    scale, hit = max(0., limit), j
                end
            end
            p[free] .+= scale .* d
            if hit != 0
                i = free[hit]
                p[i] = copysign(MAX_TRIM, d[hit]) - x[i]
                deleteat!(free, hit)
                continue
            end
        end
        # Other bounds may have made a previous constraint unnecessary.
        residual = g + H*p
        violation, release = 1e-11, 0
        for i in active
            i in free && continue
            inward = sign(x[i] + p[i]) * residual[i]
            if inward > violation
                violation, release = inward, i
            end
        end
        release == 0 && break
        push!(free, release)
    end
    return p
end

# For the n remaining seconds impose A*u ≤ b. The first difference is
# measured from zero, the correction already in effect at detection.
function steering_limits(n)
    identity = Matrix{Float64}(I, n, n)
    changes = copy(identity)
    for i in 2:n
        changes[i,i-1] = -1.
    end
    A = [identity; -identity; changes; -changes]
    b = [fill(MAX_TRIM, 2n); fill(MAX_CHANGE, 2n)]
    return (; A, b, identity)
end

# Minimize g'p + p'Hp/2 subject to A*(x+p) ≤ b, starting from feasible x.
# With H = I this gives the Euclidean projection of x-g, minus x.
function limited_step(H, g, x, limits)
    (; A, b) = limits
    n = length(x)
    rhs = b - A*x
    p = zeros(n)
    binding = Int[]
    for _ in 1:8n^2
        # Solve the equality-constrained subproblem for the current face.
        C = A[binding,:]
        result = [H C'; C zeros(length(binding),length(binding))] \ [-g; rhs[binding]]
        q = result[1:n]
        excess = A*q - rhs
        slack = rhs - A*p
        scale, hit = 1., 0
        for i in eachindex(excess)
            # Treat ties at a corner as feasible up to roundoff, so rows
            # implied by existing equalities never enter the working set.
            (excess[i] <= 1e-12 || i in binding) && continue
            gap = max(0., slack[i])
            t = gap / (gap + excess[i])
            if t < scale
                scale, hit = t, i
            end
        end
        if hit != 0
            p .+= scale .* (q .- p)
            push!(binding, hit)
        else
            isempty(binding) && return q
            # A negative multiplier allows descent by releasing that row.
            μ, release = findmin(result[n+1:end])
            μ >= -1e-11 && return q
            deleteat!(binding, release)
            p = q
        end
    end
    error("steering subproblem did not converge")
end

function recover(commands, offset, delay, reference; lookahead=0., limited=false)
    trims = [i <= delay ? 0. : -offset for i in 1:PHASES]
    active = delay+1:PHASES
    limits = limited ? steering_limits(length(active)) : nothing
    current = track(commands, trims, reference)
    baseline = current.loss
    cost = tracking_cost(current, reference, lookahead)
    evaluations = 1
    stages, buffer = similar(current.path), similar(commands)
    gradient = tracking_gradient(current, reference, stages, buffer; lookahead)
    H = tracking_metric(current; heading_scale=lookahead*cos(heading_error(current, reference)/2))
    local projected_gradient
    while true
        if limited
            g, x = gradient[active], trims[active]
            projected_gradient = maximum(abs, limited_step(limits.identity, g, x, limits))
        else
            projected_gradient = maximum(abs(trims[i] - clamp(trims[i]-gradient[i], -MAX_TRIM, MAX_TRIM))
                                         for i in active)
        end
        (projected_gradient < 5e-7 || evaluations >= 80) && break
        direction = limited ? [zeros(delay); limited_step(H[active,active], g, x, limits)] :
                              bounded_step(H, gradient, trims, active)
        slope = dot(direction, gradient)
        slope < 0 || break
        # Backtrack on the true arc loss. Count every trial, including rejections.
        scale = 1.
        while evaluations < 80
            candidate = @. clamp(trims + scale * direction, -MAX_TRIM, MAX_TRIM)
            if limited
                # The segment is feasible in exact arithmetic. Leave one
                # ulp at the largest correction for subtraction roundoff.
                prev = 0.
                width = MAX_CHANGE - eps(MAX_TRIM)
                bound = prevfloat(MAX_TRIM)
                for i in active
                    candidate[i] = clamp(candidate[i], max(-bound, prev-width), min(bound, prev+width))
                    prev = candidate[i]
                end
            end
            trial = track(commands, candidate, reference)
            evaluations += 1
            trial_cost = tracking_cost(trial, reference, lookahead)
            # Keep the original position-only line search. For the combined
            # cost, roundoff in the two terms can hide a final descent step.
            roundoff = iszero(lookahead) && !limited ? 0. : 64eps(max(1., cost))
            if trial_cost > cost + 1e-4*scale*slope + roundoff
                scale *= 0.5
                continue
            end
            next = tracking_gradient(trial, reference, stages, buffer; lookahead)
            s, y = candidate - trims, next - gradient
            sy = dot(s, y)
            if sy > 1e-15
                h = H*s
                sh = dot(s, h)
                H .+= (y*y')/sy - (h*h')/sh
            end
            current, gradient, trims, cost = trial, next, candidate, trial_cost
            break
        end
    end
    stats = (;cancel_rms=sqrt(2 * baseline), rms=sqrt(2 * current.loss),
              evaluations, projected_gradient)
    # Guided runs can be reconstructed from the eight corrections alone.
    iszero(lookahead) && !limited || return (;trims, stats...)
    tail = collect.(current.path[delay*HZ+2:end])
    return (;trims, tail, stats...)
end

function scene(name, tr, angles)
    # Rear-axle velocity and yaw rate are linear in speed. At fixed
    # steering only the signed distance matters for the exact endpoint.
    controls = [(δ, tr.knots[i+1].p - tr.knots[i].p, 1.) for (i,δ) in enumerate(angles)]
    knots = bicycle_rollout(START, controls; L)
    path = [collect(START)]
    sensitivity = [zeros(3)]
    state = reshape(collect(START), 3, 1)
    max_position = max_heading = 0.
    calls = 0
    grid = (1:HZ) ./ HZ
    for (i, δ) in enumerate(angles)
        # Restart at every steering discontinuity, carrying forward the
        # numerical result so global drift remains observable.
        function field!(out, x, t)
            _, v, _ = longitudinal(tr, i, t[1])
            out[:,1] .= bicycle_velocity(x[3], δ, v; L)
        end
        # All samples in the phase propagate from the same knot. For
        # one common offset ε, d pose / dε = A * d start / dε + B[:,1].
        initial_slope = last(sensitivity)
        function compare(_, h, sample)
            p = first(longitudinal(tr, i, h))
            arc = bicycle_step_jacobian(knots[i], δ, (p-tr.knots[i].p)/h, h; L)
            push!(path, collect(arc.next))
            push!(sensitivity, arc.A * initial_slope + arc.B[:,1])
            dx, dy, dθ = arc.next .- view(sample, :, 1)
            max_position = max(max_position, hypot(dx, dy))
            max_heading = max(max_heading, abs(dθ))
        end
        solve = adaptive_integrate_field(field!, state; inplace=true, saveat=grid,
                                         atol=[1e-11,1e-11,1e-12], rtol=1e-11,
                                         on_sample=compare)
        state = solve.state
        calls += solve.evaluations
    end
    @assert max_position < 1e-8 && max_heading < 1e-9
    estimates = [euler(tr, angles, dt) for dt in PERIODS]
    offsets = [offset_path(tr, angles, deg2rad(b)) for b in BIASES]
    trims = [corrections(tr, controls, deg2rad(b), last(knots)) for b in BIASES]
    biases = deg2rad.(BIASES)
    samples = [sampled_controls(tr, angles, offset) for offset in biases]
    recovery = map(samples, biases) do commands, offset
        [recover(commands, offset, delay, path) for delay in DELAYS]
    end
    guided = map(samples, biases) do commands, offset
        [[recover(commands, offset, delay, path; lookahead) for lookahead in LOOKAHEADS]
         for delay in DELAYS]
    end
    limited = map(samples, biases) do commands, offset
        [[recover(commands, offset, delay, path; lookahead, limited=true)
          for lookahead in (0., LOOKAHEADS...)] for delay in DELAYS]
    end
    return (;name, angles, path, estimates, max_position, max_heading, calls,
            sensitivity, offsets, trims, recovery, guided, limited)
end

function examples()
    tr = route()
    index = MotionMetricIndex(tr)
    m = motion_metrics(index)
    # Trailing one-second windows are clipped at the start of the drive.
    rolling = map(0:HZ*PHASES) do j
        t = j/HZ
        w = motion_metrics(index; t_start=t-1, t_stop=t)
        [w.rms_velocity, w.rms_acceleration, w.rms_jerk]
    end
    metrics = (;m.rms_velocity, m.rms_acceleration, m.rms_jerk)
    profile = [collect(longitudinal(tr, 1, 0.))]
    for i in 1:PHASES, j in 1:HZ
        push!(profile, collect(longitudinal(tr, i, j/HZ)))
    end
    turn = atan(L * π / (tr.knots[6].p-tr.knots[4].p))
    scenes = [
        scene("连续转弯", tr, deg2rad.([0,0,18,10,-10,-18,0,0])),
        scene("绕行变道", tr, deg2rad.([0,22,16,-23,-23,16,22,0])),
        scene("发卡弯", tr, [0.,0.,0.,turn,turn,0.,0.,0.]),
    ]
    return (;hz=HZ, wheelbase=L, periods=PERIODS, biases=BIASES, delays=DELAYS, lookaheads=LOOKAHEADS,
            max_change=MAX_CHANGE, profile, metrics, rolling, scenes)
end

export_lab(path,data=examples()) = export_html(path, joinpath(@__DIR__,"drive_lab.html"),
                                               "__JULIAFUN_DRIVE_DATA__", data)

function run(args=ARGS)
    length(args)==1 || error("usage: julia --project=core examples/drive_lab.jl output.html")
    path = abspath(only(args))
    ispath(path) && error("choose a new output path")
    println(export_lab(path))
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && DriveLab.run()
