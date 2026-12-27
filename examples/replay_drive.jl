# julia --startup-file=no --project=core examples/replay_drive.jl [--suggest | --improve N [--output-dir DIR]] CSV...
isdefined(@__MODULE__, :DriveLab) || include("drive_lab.jl")

"""Validate the drive lab's delayed-recovery exports and compare each plan to its Julia solution."""
module DriveReplay
import ..DriveLab as D

const HEADER = "scene,bias_deg,t_s,distance_m,speed_m_s,acceleration_m_s2,steer_rad,delay_s,trim_rad," *
               "x_m,y_m,heading_rad,calibrated_x_m,calibrated_y_m,calibrated_heading_rad," *
               "corrected_x_m,corrected_y_m,corrected_heading_rad,calibrated_error_m,error_m"
const DECIMAL = r"\A[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\z"
const TRIM_KEYS = ntuple(i -> Symbol("trim_", i-1, "_rad"), D.PHASES)

invalid(line, field, why) = throw(ArgumentError("line $line, $field: $why"))

# These exports only contain unquoted scene names and decimal numbers.
# Parse exactly the four supported schemas, independently of the filename.
function read_samples(io, n)
    header = chopprefix(readline(io), "\ufeff")
    suffix = occursin(",lookahead_m", header) ? ",lookahead_m" : ""
    endswith(header, ",max_trim_change_deg") && (suffix *= ",max_trim_change_deg")
    header == HEADER * suffix || invalid(1, "header", "expected a delayed-recovery CSV")
    names = split(header, ',')
    columns = Dict(String(key) => Vector{Float64}(undef, n) for key in names[2:end])
    scene = ""
    for k in 1:n
        eof(io) && invalid(k+1, "row", "expected $n samples")
        line = readline(io)
        isvalid(line) || invalid(k+1, "row", "expected UTF-8")
        fields = split(line, ','; keepempty=true)
        length(fields) == length(names) || invalid(k+1, "row", "wrong number of columns")
        k == 1 && (scene = String(fields[1]))
        fields[1] == scene || invalid(k+1, "scene", "changed during the drive")
        for j in 2:length(names)
            token = fields[j]
            value = occursin(DECIMAL, token) ? tryparse(Float64, token) : nothing
            (isnothing(value) || !isfinite(value)) && invalid(k+1, names[j], "expected a finite decimal")
            columns[names[j]][k] = value
        end
    end
    eof(io) || invalid(n+2, "row", "extra sample")
    return scene, columns
end

function selection(columns, name, choices)
    values = columns[name]
    index = findfirst(==(first(values)), choices)
    isnothing(index) && invalid(2, name, "expected one of $choices")
    changed = findfirst(!=(first(values)), values)
    isnothing(changed) || invalid(changed+1, name, "changed during the drive")
    return index
end

# A row's command starts at its timestamp, even at a change of phase.
# The last row repeats the last command, with no additional motion.
phase(k) = min(1 + (k-1) ÷ D.HZ, D.PHASES)

function schedule(columns, delay, limited)
    values = columns["trim_rad"]
    trims = values[1:D.HZ:end-1]
    prev = 0.
    for (i, u) in enumerate(trims)
        line = (i-1)*D.HZ+2
        i <= delay && !iszero(u) && invalid(line, "trim_rad", "nonzero before detection")
        abs(u) <= D.MAX_TRIM || invalid(line, "trim_rad", "exceeds ±6 degrees")
        if limited && abs(u-prev) > D.MAX_CHANGE
            invalid(line, "trim_rad", "change exceeds 3 degrees")
        end
        prev = u
    end
    for k in eachindex(values)
        values[k] == trims[phase(k)] || invalid(k+1, "trim_rad", "changed within a phase")
    end
    return trims
end

distance(a, b) = hypot(a[1]-b[1], a[2]-b[2])

function verify_samples(columns, profile, scene, calibrated, corrected)
    # Absolute tolerance covers browser/Julia trigonometry and roundoff from
    # re-anchoring the calibrated tail instead of integrating it step by step.
    function check(k, name, expected)
        actual = columns[name][k]
        abs(actual-expected) <= 1e-10 || invalid(k+1, name, "expected $expected, got $actual")
    end
    for k in eachindex(profile)
        columns["t_s"][k] == (k-1)/D.HZ || invalid(k+1, "t_s", "unexpected sample time")
        check(k, "steer_rad", scene.angles[phase(k)])
        for (name, value) in zip(("distance_m","speed_m_s","acceleration_m_s2"), profile[k])
            check(k, name, value)
        end
        ref = scene.path[k]
        for (prefix, pose) in (("",ref), ("calibrated_",calibrated[k]), ("corrected_",corrected[k]))
            for (name, value) in zip(("x_m","y_m","heading_rad"), pose)
                check(k, prefix * name, value)
            end
        end
        for (name, pose) in (("calibrated_error_m",calibrated[k]), ("error_m",corrected[k]))
            columns[name][k] >= 0 || invalid(k+1, name, "negative distance")
            check(k, name, distance(ref, pose))
        end
    end
end

yaw_degrees(turn) = rad2deg(abs(rem2pi(turn, RoundNearest)))

function metrics(trial, reference, trims, lookahead)
    yaw = yaw_degrees(D.heading_error(trial, reference))
    change = maximum(abs, diff([0.; trims]))
    return (;rms=sqrt(2 * trial.loss), yaw, change=rad2deg(change),
            cost=D.tracking_cost(trial, reference, lookahead))
end

# Rebuild all three paths in the browser's 321-row import format. The
# calibration is independent of every manual or automatically chosen edit.
function write_drive(io, settings, data, scene, calibration, result)
    d, limit = settings.lookahead_m, settings.max_trim_change_deg
    println(io, "\ufeff", HEADER, iszero(d) ? "" : ",lookahead_m",
            isempty(limit) ? "" : ",max_trim_change_deg")
    for k in eachindex(data.profile)
        i = phase(k)
        ref, before, after = scene.path[k], calibration.path[k], result.trial.path[k]
        values = (scene.name, settings.bias_deg, (k-1)/data.hz, data.profile[k]...,
                  scene.angles[i], settings.delay_s, result.trims[i], ref..., before...,
                  after..., distance(ref,before), distance(ref,after))
        print(io, join(values, ','))
        iszero(d) || print(io, ',', d)
        isempty(limit) || print(io, ',', limit)
        println(io)
    end
end

"""Verify one 40 Hz drive. Report metrics, single changes, or the history of up to improve edits."""
function replay(io, data=D.examples(), tr=D.route(); suggest=false, improve=nothing, trajectory=nothing)
    suggest && !isnothing(improve) && throw(ArgumentError("choose either suggest or improve"))
    isnothing(improve) && !isnothing(trajectory) && throw(ArgumentError("trajectory requires improve"))
    name, columns = read_samples(io, length(data.profile))
    s = findfirst(scene -> scene.name == name, data.scenes)
    isnothing(s) && invalid(2, "scene", "unknown route")
    scene = data.scenes[s]
    b = selection(columns, "bias_deg", data.biases)
    t = selection(columns, "delay_s", data.delays)
    g = haskey(columns, "lookahead_m") ? selection(columns, "lookahead_m", data.lookaheads) : 0
    limited = haskey(columns, "max_trim_change_deg")
    limited && selection(columns, "max_trim_change_deg", (3.,))
    offset, delay = deg2rad(data.biases[b]), data.delays[t]
    d = iszero(g) ? 0. : data.lookaheads[g]
    trims = schedule(columns, delay, limited)
    commands = D.sampled_controls(tr, scene.angles, offset)
    cancel = [i <= delay ? 0. : -offset for i in eachindex(trims)]
    calibrated = D.track(commands, cancel, scene.path)
    trial = D.track(commands, trims, scene.path)
    verify_samples(columns, data.profile, scene, calibrated.path, trial.path)
    settings = (;scene=name, bias_deg=data.biases[b], delay_s=delay, lookahead_m=d,
                 max_trim_change_deg=limited ? "3" : "")
    if !isnothing(improve)
        result = D.improve_trims(commands, trims, delay, scene.path, improve; lookahead=d, limited, trial)
        isnothing(trajectory) || write_drive(trajectory, settings, data, scene, calibrated, result)
        return map(result.history) do row
            (;settings..., step=row.step, max_steps=improve, status=row.status,
              start_s=something(row.start,""), from_trim_rad=something(row.from,""),
              to_trim_rad=something(row.to,""), rms_m=row.rms,
              final_heading_error_deg=yaw_degrees(row.heading), cost_m2=row.cost, gain_m2=row.gain,
              NamedTuple{TRIM_KEYS}(row.trims)...)
        end
    end
    r = metrics(trial, scene.path, trims, d)
    if suggest
        search = D.suggest_trims(commands, trims, delay, scene.path; lookahead=d, limited, trial)
        return map(search.choices) do row
            (;settings..., start_s=row.start, candidates=row.candidates,
              trim_rad=trims[row.start+1], suggested_trim_rad=row.trim,
              rms_m=r.rms, final_heading_error_deg=r.yaw, cost_m2=r.cost,
              suggested_rms_m=sqrt(2 * row.loss),
              suggested_final_heading_error_deg=yaw_degrees(row.heading),
              suggested_cost_m2=row.cost, gain_m2=row.gain, is_best=Int(row.start == search.best))
        end
    end
    # A valid manual plan may perform worse than simple calibration.
    plan = if limited
        scene.limited[b][t][g+1]
    elseif iszero(g)
        scene.recovery[b][t]
    else
        scene.guided[b][t][g]
    end
    automatic = D.track(commands, plan.trims, scene.path)
    a = metrics(automatic, scene.path, plan.trims, d)
    return (;settings..., rms_m=r.rms, final_heading_error_deg=r.yaw,
            peak_trim_change_deg=r.change, cost_m2=r.cost, auto_rms_m=a.rms,
            auto_final_heading_error_deg=a.yaw, auto_peak_trim_change_deg=a.change,
            auto_cost_m2=a.cost, delta_cost_m2=r.cost-a.cost)
end

function run(args=ARGS; output=stdout, errors=stderr, data=nothing)
    suggest = !isempty(args) && first(args) == "--suggest"
    editing = !isempty(args) && first(args) == "--improve"
    improve = editing && length(args)>=2 ? tryparse(Int, args[2]) : nothing
    paths = editing ? args[3:end] : suggest ? args[2:end] : args
    directory = nothing
    if editing && length(paths)>=2 && first(paths) == "--output-dir"
        directory = paths[2]
        paths = paths[3:end]
    end
    if isempty(paths) || any(startswith("--"), paths) ||
       (editing && (isnothing(improve) || !(1 <= improve <= D.MAX_EDITS))) ||
       (!isnothing(directory) && startswith(directory,"--"))
        println(errors, "usage: julia --startup-file=no --project=core examples/replay_drive.jl ",
                "[--suggest | --improve N [--output-dir NEW_DIR]] CSV... (1 <= N <= $(D.MAX_EDITS))")
        return 2
    end
    if !isnothing(directory)
        try
            mkdir(directory)
        catch err
            err isa Union{SystemError,Base.IOError} || rethrow()
            println(errors, "choose a new output directory: ", sprint(showerror, err))
            return 1
        end
    end
    isnothing(data) && (data = D.examples())
    tr = D.route()
    status, header = 0, false
    for (index,path) in enumerate(paths)
        result = try
            trajectory = isnothing(directory) ? nothing : IOBuffer()
            rows = open(io -> replay(io, data, tr; suggest, improve, trajectory), path)
            if !isnothing(directory)
                # Number by input order, including skipped files and repeated names.
                target = joinpath(directory, "plan-$(lpad(index,4,'0')).csv")
                mktemp(directory) do temp, file
                    write(file, take!(trajectory))
                    close(file)
                    mv(temp, target)
                end
            end
            rows
        catch err
            err isa Union{ArgumentError,SystemError,Base.IOError} || rethrow()
            println(errors, path, ": ", sprint(showerror, err))
            status = 1
            continue
        end
        for row in (suggest || editing ? result : (result,))
            header || println(output, "file,", join(keys(row), ','))
            header = true
            println(output, '"', replace(path, '"'=>"\"\""), "\",", join(values(row), ','))
        end
    end
    return status
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && exit(DriveReplay.run())
