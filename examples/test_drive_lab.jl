using Test
include("drive_lab.jl")
include("replay_drive.jl")

# Measure the heading mismatch by subtracting unit direction vectors. This
# checks the optimizer's half-angle formula without duplicating it.
function recovery_metrics(path, reference)
    rms = sqrt(sum((path[k][1]-reference[k][1])^2 + (path[k][2]-reference[k][2])^2
                   for k in 2:length(path)) / (length(path)-1))
    θ, target = last(path)[3], last(reference)[3]
    chord = hypot(cos(θ)-cos(target), sin(θ)-sin(target))
    return (; rms, chord)
end

score(metrics, d) = (metrics.rms^2 + (d * metrics.chord)^2)/2

# Export a full manual drive using offset_path rather than the replay
# command's track calls. Angles belong to step beginnings, poses to nodes.
function recovery_csv(tr, data, scene, bias, delay, trims, d, limited)
    offset = deg2rad(bias)
    cancel = [i <= delay ? 0. : -offset for i in eachindex(trims)]
    simple = DriveLab.offset_path(tr, scene.angles + cancel, offset)
    corrected = DriveLab.offset_path(tr, scene.angles + trims, offset)
    distance(a,b) = hypot(a[1]-b[1], a[2]-b[2])
    header = DriveReplay.HEADER * (iszero(d) ? "" : ",lookahead_m") *
             (limited ? ",max_trim_change_deg" : "")
    rows = ["\ufeff" * header]
    for (k, ref) in enumerate(scene.path)
        i = min(length(trims), fld(k-1,data.hz)+1)
        row = (scene.name, bias, (k-1)/data.hz, data.profile[k]..., scene.angles[i], delay,
               trims[i], ref..., simple[k]..., corrected[k]...,
               distance(ref, simple[k]), distance(ref, corrected[k]))
        push!(rows, join(row, ',') * (iszero(d) ? "" : ",$d") * (limited ? ",3" : ""))
    end
    return join(rows, "\r\n"), recovery_metrics(corrected, scene.path)
end

function change_cell(text, row, col, replacement)
    lines = split(text, "\r\n")
    cells = split(lines[row], ',')
    cells[col] = replacement
    lines[row] = join(cells, ',')
    return join(lines, "\r\n")
end

function check_replay(data, tr)
    scene = data.scenes[2]
    bias, delay = last(data.biases), 2
    export_plan(u, d, limited) = recovery_csv(tr, data, scene, bias, delay, u, d, limited)
    verify(text) = DriveReplay.replay(IOBuffer(text), data, tr)
    # A deliberately poor but feasible manual schedule, including exact
    # amplitude and rate boundaries and an initial change from zero.
    trims = deg2rad.([0.,0.,3.,6.,3.,0.,-3.,-6.])
    for d in (0., data.lookaheads...), limited in (false, true)
        text, measured = export_plan(trims, d, limited)
        row = verify(text)
        @test (row.scene, row.bias_deg, row.delay_s) == (scene.name, bias, delay)
        @test row.lookahead_m == d && row.max_trim_change_deg == (limited ? "3" : "")
        @test row.rms_m ≈ measured.rms atol=1e-11
        @test row.rms_m > scene.recovery[end][delay].cancel_rms
        @test row.final_heading_error_deg ≈ rad2deg(2asin(measured.chord/2)) atol=1e-10
        @test row.peak_trim_change_deg ≈ 3.
        @test row.cost_m2 ≈ score(measured, d) atol=1e-10
        @test row.delta_cost_m2 == row.cost_m2 - row.auto_cost_m2 > 0
        commands = DriveLab.sampled_controls(tr, scene.angles, deg2rad(bias))
        plan = DriveLab.recover(commands, deg2rad(bias), delay, scene.path; lookahead=d, limited)
        original, _ = export_plan(plan.trims, d, limited)
        auto = verify(replace(original, "\ufeff"=>"", "\r\n"=>"\n") * "\n")
        @test auto.delta_cost_m2 ≈ 0. atol=1e-12
        @test row.auto_rms_m ≈ auto.rms_m && auto.rms_m ≈ plan.rms
        @test row.auto_final_heading_error_deg ≈ auto.final_heading_error_deg
        @test row.auto_peak_trim_change_deg ≈ auto.peak_trim_change_deg
    end
    # Supply consistent poses even for illegal schedules. The constraints
    # must reject these before a comparison to the automatic solution.
    for (i, u, limited) in ((2,1e-13,true), (3,nextfloat(data.max_change),true),
                            (4,-data.max_change,true), (4,nextfloat(deg2rad(6.)),false))
        illegal = copy(trims)
        illegal[i] = u
        @test_throws ArgumentError verify(first(export_plan(illegal, 8., limited)))
    end
    text, _ = export_plan(trims, 8., true)
    for col in 1:22
        @test_throws ArgumentError verify(change_cell(text, 103, col, "17"))
    end
    for bad in ("", "NaN", "Inf", "1e999", "0x0", "0 0", "0,0")
        @test_throws ArgumentError verify(change_cell(text, 2, 3, bad))
    end
    @test_throws ArgumentError verify(change_cell(text, 322, 9, "0"))
    @test_throws ArgumentError verify(replace(text, scene.name=>"unknown"))
    @test_throws ArgumentError verify(replace(text, "t_s,distance_m"=>"distance_m,t_s"))
    @test_throws ArgumentError verify(text * "\r\n\r\n")
    @test_throws ArgumentError verify(first(split(text, "\r\n")))
    mktempdir() do dir
        path = joinpath(dir, "manual,plan.csv")
        bad = joinpath(dir, "invalid.csv")
        write(path, text)
        write(bad, change_cell(text, 8, 16, "5"))
        output, errors = IOBuffer(), IOBuffer()
        @test DriveReplay.run([bad,path,path]; output, errors, data) == 1
        @test occursin("line 8, corrected_x_m", String(take!(errors)))
        report = readlines(IOBuffer(take!(output)))
        @test length(report) == 3 && report[2] == report[3]
        @test startswith(report[2], "\"$path\",")
        @test DriveReplay.run([path]; output, errors, data) == 0
        @test DriveReplay.run(String[]; output, errors, data) == 2
    end
end

# Maximize a linear functional over the rate-limited corrections. At a
# vertex, each chain of tight differences must connect to zero or a ±6°
# bound, so all entries are multiples of 3°. A five-state DP suffices.
function steering_support(normal, width)
    best = [-Inf, -Inf, 0., -Inf, -Inf]
    for component in normal
        best = [maximum(best[max(1,j-1):min(5,j+1)]) + (j-3)*width*component for j in 1:5]
    end
    return maximum(best)
end

function check_recovery(tr, scene, data, commands, offset, delay, plans; unrestricted=nothing)
    limited = !isnothing(unrestricted)
    distances = (0., data.lookaheads...)
    drive(u) = DriveLab.offset_path(tr, scene.angles + u, offset)
    metrics(u) = recovery_metrics(drive(u), scene.path)
    cancel = [i <= delay ? 0. : -offset for i in eachindex(scene.angles)]
    simple = drive(cancel)
    baseline = recovery_metrics(simple, scene.path)
    results = map(run -> metrics(run.trims), plans)
    # These are empirical trade-offs on the three test routes.
    @test results[1].chord > results[2].chord > results[3].chord
    @test results[1].rms <= results[2].rms <= results[3].rms
    @test results[2].chord < baseline.chord
    @test results[3].rms < baseline.rms

    for (index, (run, d, result)) in enumerate(zip(plans, distances, results))
        @test length(run.trims) == length(scene.angles)
        @test all(iszero, run.trims[1:delay])
        @test maximum(abs, run.trims) <= deg2rad(6.)
        @test run.cancel_rms ≈ baseline.rms atol=1e-11
        @test run.rms ≈ result.rms atol=1e-11
        @test 0 < run.rms < run.cancel_rms
        @test 1 <= run.evaluations <= 80
        @test 0 <= run.projected_gradient < 1e-5
        trial = DriveLab.track(commands, run.trims, scene.path)
        gradient = DriveLab.tracking_gradient(trial, scene.path, similar(trial.path),
                                              similar(commands); lookahead=d)
        active = delay+1:length(run.trims)
        if limited
            @test maximum(abs, diff(run.trims)) <= data.max_change
            x, g = run.trims[active], gradient[active]
            limits = DriveLab.steering_limits(length(x))
            step = DriveLab.limited_step(limits.identity, g, x, limits)
            @test run.projected_gradient ≈ maximum(abs, step) atol=1e-12
            # Check the projection independently: y = P(x-g) iff y is
            # feasible and maximizes (x-g-y)'v over all feasible v.
            y, normal = x + step, -(g + step)
            @test maximum(abs, y) <= deg2rad(6.) + 1e-11
            @test maximum(abs, diff([0.; y])) <= data.max_change + 1e-11
            @test sum(normal .* y) ≈ steering_support(normal, data.max_change) atol=1e-9
        else
            projected = clamp.(run.trims .- gradient, -deg2rad(6.), deg2rad(6.))
            @test run.projected_gradient ≈ maximum(abs, (projected - run.trims)[active]) atol=1e-12
        end
        prefix = delay*data.hz + 1
        @test all(collect(trial.path[k]) == simple[k] for k in 1:prefix)
        if iszero(d) && !limited
            @test length(run.tail) == length(trial.path)-prefix
            @test all(collect(trial.path[k+prefix]) == p for (k,p) in enumerate(run.tail))
        else
            @test !hasproperty(run, :tail)
        end

        cost = score(result, d)
        @test DriveLab.tracking_cost(trial, scene.path, d) ≈ cost atol=1e-11
        @test cost < score(baseline, d)
        @test all(cost <= score(other, d) + 1e-11 for other in results)
        if limited
            other = unrestricted[index].trims
            original_cost = score(metrics(other), d)
            @test cost >= original_cost - 1e-10
            if maximum(abs, diff(other)) <= data.max_change
                @test cost ≈ original_cost atol=1e-10
            end
        end
        # Nudge a command or, under rate limits, one increment (shifting
        # all subsequent commands). Rebuild every feasible perturbed path.
        for i in delay+1:length(run.trims), direction in (-1, 1)
            candidate = copy(run.trims)
            stop = limited ? length(candidate) : i
            candidate[i:stop] .+= deg2rad(0.1 * direction)
            maximum(abs, candidate) > deg2rad(6.) + 1e-12 && continue
            limited && maximum(abs, diff(candidate)) > data.max_change + 1e-12 && continue
            @test score(metrics(candidate), d) >= cost - 1e-11
        end
    end

    # Check eight shared steering derivatives and the terminal metric before
    # optimization, when the final heading difference is still appreciable.
    delay == 2 && !limited || return
    trial = DriveLab.track(commands, cancel, scene.path)
    h = 1e-6
    perturbed = map(eachindex(cancel)) do i
        delta = zeros(length(cancel))
        delta[i] = h
        drive(cancel + delta), drive(cancel - delta)
    end
    nominal = DriveLab.tracking_metric(trial)
    for d in distances
        g = DriveLab.tracking_gradient(trial, scene.path, similar(trial.path),
                                       similar(commands); lookahead=d)
        row = zeros(length(cancel))
        for (i, (plus, minus)) in enumerate(perturbed)
            hi = score(recovery_metrics(plus, scene.path), d)
            lo = score(recovery_metrics(minus, scene.path), d)
            @test g[i] ≈ (hi-lo)/(2h) atol=2e-7 rtol=1e-7
            row[i] = d * (last(plus)[3] - last(minus)[3]) / (2h)
        end
        scale = d * cos((last(trial.path)[3]-last(scene.path)[3])/2)
        H = DriveLab.tracking_metric(trial; heading_scale=scale)
        @test H - nominal ≈ (1-baseline.chord^2/4) .* (row * row') atol=1e-7 rtol=1e-7
    end
end

@testset "Offline drive lab" begin
    data = DriveLab.examples()
    @test length(data.scenes) == 3
    @test length(data.profile) == 8 * data.hz+1
    @test all(s -> s[2] > 0, data.profile)
    @test last(data.profile) ≈ [40.,2.,0.]
    @test data.metrics.rms_velocity > 40/8
    @test data.metrics.rms_jerk ≈ sqrt(12/7)
    tr = DriveLab.route()
    @testset "Delayed-recovery CSV replay" begin
        check_replay(data, tr)
    end
    @test length(data.rolling) == length(data.profile)
    @test first(data.rolling) == zeros(3)
    for i in 0:length(data.rolling)-1
        t = i/data.hz
        ref = DriveLab.motion_metrics(tr; t_start=t-1, t_stop=t)
        @test data.rolling[i+1] == [ref.rms_velocity, ref.rms_acceleration, ref.rms_jerk]
    end
    @test issorted(data.biases) && data.biases == -reverse(data.biases)
    for scene in data.scenes
        @test scene.max_position < 1e-8
        @test scene.max_heading < 1e-9
        @test scene.calls > 0
        @test length(scene.path) == length(data.profile)
        @test length(scene.estimates) == length(data.periods)
        @test first(scene.path) == zeros(3)
        # Independently check each arc against the turning circle and
        # each displayed heading against the accumulated signed distance.
        for k in 1:length(scene.path)-1
            x, y, θ = scene.path[k]
            x1, y1, θ1 = scene.path[k+1]
            ds = data.profile[k+1][1] - data.profile[k][1]
            κ = tan(scene.angles[cld(k,data.hz)]) / data.wheelbase
            @test θ1 ≈ θ + κ*ds atol=1e-13
            if iszero(κ)
                @test [x1-x,y1-y] ≈ ds .* [cos(θ),sin(θ)] atol=1e-13
            else
                @test [x1-x,y1-y] ≈ [sin(θ1)-sin(θ),cos(θ)-cos(θ1)] ./ κ atol=1e-13
            end
        end
        # One perturbation affects all eight commands. Check the
        # propagated analytic derivative against two full fresh drives.
        @test length(scene.sensitivity) == length(scene.path)
        @test length(scene.offsets) == length(data.biases)
        h = 1e-6
        plus = DriveLab.offset_path(tr, scene.angles, h)
        minus = DriveLab.offset_path(tr, scene.angles, -h)
        @test all(eachindex(scene.path)) do k
            isapprox(scene.sensitivity[k], (plus[k]-minus[k])/(2h); atol=1e-7, rtol=1e-9)
        end
        residuals = Float64[]
        @test length(scene.trims) == length(data.biases)
        @test length(scene.recovery) == length(data.biases)
        @test length(scene.guided) == length(data.biases)
        @test length(scene.limited) == length(data.biases)
        @test data.max_change == deg2rad(3.)
        @test data.delays == [1,2,3,4]
        @test data.lookaheads == [2.7, 8.]
        # An already aligned path needs only the initial evaluation.
        aligned = DriveLab.sampled_controls(tr, scene.angles, 0.)
        for lookahead in (0., data.lookaheads...), limited in (false, true)
            clean = DriveLab.recover(aligned, 0., 2, scene.path; lookahead, limited)
            @test clean.evaluations == 1
            @test all(iszero, clean.trims)
        end
        for (degrees, runs, guided, limited) in zip(data.biases, scene.recovery, scene.guided, scene.limited)
            offset = deg2rad(degrees)
            commands = DriveLab.sampled_controls(tr, scene.angles, offset)
            @test length(runs) == length(guided) == length(limited) == length(data.delays)
            for (delay, run, alternatives, smooth) in zip(data.delays, runs, guided, limited)
                @test length(alternatives) == length(data.lookaheads)
                unrestricted = (run, alternatives...)
                @test length(smooth) == length(unrestricted)
                check_recovery(tr, scene, data, commands, offset, delay, unrestricted)
                check_recovery(tr, scene, data, commands, offset, delay, smooth; unrestricted)
            end
        end
        for (degrees, biased, trials) in zip(data.biases, scene.offsets, scene.trims)
            @test length(biased) == length(scene.path)
            @test first(biased) == zeros(3)
            # Independent yaw integral over the eight physical phases.
            ε = deg2rad(degrees)
            yaw = sum((tr.knots[i+1].p-tr.knots[i].p)*tan(δ+ε)/data.wheelbase
                      for (i,δ) in enumerate(scene.angles))
            @test last(biased)[3] ≈ yaw atol=1e-12
            push!(residuals, maximum(eachindex(biased)) do k
                d = biased[k] - (scene.path[k] + ε*scene.sensitivity[k])
                hypot(d[1],d[2])
            end)
            # Perturb one physical second at a time, holding the bias on
            # all eight commands. Check the bounded linear fit independently
            # of the reverse sweep and re-integrate all 320 display steps.
            @test length(trials) == length(scene.angles)
            ex, ey = last(biased) - last(scene.path)
            @test minimum(t.error for t in trials) < hypot(ex, ey)
            for (i, trial) in enumerate(trials)
                function drive(change)
                    angles = copy(scene.angles)
                    angles[i] += change
                    DriveLab.offset_path(tr, angles, ε)
                end
                jx, jy = (last(drive(h)) - last(drive(-h))) / (2h)
                fit = -(ex*jx + ey*jy) / (jx^2 + jy^2)
                @test trial.trim ≈ clamp(fit, -deg2rad(6.), deg2rad(6.)) atol=1e-8
                @test abs(trial.trim) <= deg2rad(6.)
                corrected = drive(trial.trim)
                @test length(trial.arc) == data.hz
                @test all(isapprox(p, corrected[(i-1)*data.hz+k+1]; atol=1e-11)
                          for (k,p) in enumerate(trial.arc))
                dx, dy = last(corrected) - last(scene.path)
                @test trial.error ≈ hypot(dx, dy) atol=1e-11
            end
        end
        for (a,b,c) in (residuals[3:-1:1], residuals[4:6])
            @test 0 < a < b < c
            @test 3.5 < b/a < 4.5 && 3.5 < c/b < 4.5
        end
        errors = Float64[]
        for (dt,path) in zip(data.periods,scene.estimates)
            @test length(path) == length(scene.path)
            @test first(path) == first(scene.path)
            stride = round(Int,dt*data.hz)
            for k in 1:stride:length(path)-1
                x, y, θ = path[k]
                δ = scene.angles[cld(k,data.hz)]
                d = dt * data.profile[k][2]
                @test path[k+stride] ≈ [x+d*cos(θ), y+d*sin(θ), θ+d*tan(δ)/data.wheelbase]
                if stride > 1
                    @test path[k+1] ≈ path[k] + (path[k+stride]-path[k])/stride
                end
            end
            push!(errors, maximum(hypot(a[1]-b[1],a[2]-b[2]) for (a,b) in zip(path,scene.path)))
        end
        @test all(diff(errors) .< 0)
        @test last(errors) < 0.07 * first(errors)
    end
    # The hairpin consists of equal straights and a half-circle.
    diameter = 2*(tr.knots[6].p-tr.knots[4].p)/π
    @test last(data.scenes[3].path) ≈ [0,diameter,π]
    mktempdir() do dir
        target = joinpath(dir, "lab.html")
        @test DriveLab.export_lab(target,data) == target
        html = read(target,String)
        @test occursin(sprint(DriveLab.json,data),html)
        @test !occursin("__JULIAFUN_DRIVE_DATA__",html)
        @test !occursin(r"<(?:script|link|img)[^>]*\s(?:src|href)=",html)
        @test_throws ErrorException DriveLab.run([target])
        @test_throws ErrorException DriveLab.export_lab(target,data)
        @test read(target,String) == html
    end
end
