# Read the paired recordings without loading a simulator or checkpoint.
using JSON3
using Statistics: mean

function stop_index(report)
    seeds = report.first_seed:report.last_seed
    !isempty(seeds) && first(seeds)>1 || throw(ArgumentError("expected perturbed starts"))
    index = Dict{Tuple{Int,String},Any}()
    for r in report.rows
        id = (r.seed,r.name)
        haskey(index,id) && throw(ArgumentError("duplicate stop trial $id"))
        r.seed in seeds && r.mode=="timing" || throw(ArgumentError("invalid trial $id"))
        isnothing(r.fall)==!isnothing(r.extension) ||
            throw(ArgumentError("extension inconsistent with original fall in $id"))
        r.extended_passed && !r.passed && throw(ArgumentError("changed deadline in $id"))
        index[id] = r
    end
    length(unique(last(k) for k in keys(index)))==6 && length(index)==6*length(seeds) ||
        throw(ArgumentError("expected six starts per seed"))
    index
end

function compare_stops(before,after)
    for name in (:first_seed,:last_seed,:rules,:schedule,:perturbations)
        getproperty(before,name)==getproperty(after,name) ||
            throw(ArgumentError("incompatible reports: $name"))
    end
    a,b = stop_index(before),stop_index(after)
    keys(a)==keys(b) || throw(ArgumentError("different starts"))
    ids = sort!(collect(keys(a)))
    all(k->a[k].walks==b[k].walks,ids) || throw(ArgumentError("different walking durations"))
    function paired(field)
        ok(r) = getproperty(r,field)
        old = count(k->ok(a[k]),ids)
        new = count(k->ok(b[k]),ids)
        both = count(k->ok(a[k]) && ok(b[k]),ids)
        (;old,new,both,improved=new-both,regressed=old-both)
    end
    function falls(d)
        phases = (:stand,:walk1,:stop1,:walk2,:stop2,:extension)
        (;(ph=>count(k->d[k].fall_phase==String(ph),ids) for ph in phases)...)
    end
    # Compare speed and displacement on the same completed successes,
    # keeping falls and failed stops in the pass-rate denominator above.
    common = [k for k in ids if a[k].extended_passed && b[k].extended_passed]
    function metrics(d)
        isempty(common) && return nothing
        function stats(f)
            values = [f(d[k]) for k in common]
            (;mean=mean(values),maximum=maximum(values))
        end
        (;speed_2s=stats(r->last(r.segments).end_speed),
          speed_5s=stats(r->r.extension.end_speed),
          drift_2s=stats(r->last(r.segments).stop_drift),
          drift_5s=stats(r->r.extension.stop_drift))
    end
    (;episodes=length(ids),original=paired(:passed),extended=paired(:extended_passed),
      falls=(;old=falls(a),new=falls(b)),common=(;episodes=length(common),old=metrics(a),new=metrics(b)))
end

function stop_report(dir)
    load(name) = JSON3.read(read(joinpath(dir,name*".json")))
    known = load("previous-known"),load("known")
    held = load("previous-held"),load("held")
    last_seed = first(known).last_seed
    last_seed < first(held).first_seed || throw(ArgumentError("overlapping seed ranges"))
    all(known[i].policy_sha256==held[i].policy_sha256 for i in 1:2) ||
        throw(ArgumentError("controller changed between seed ranges"))
    (;before=known[1].policy_sha256,after=known[2].policy_sha256,
      known=compare_stops(known...),held=compare_stops(held...))
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)<=1 || error("usage: compare_stops.jl [results/balance/stops]")
    println(JSON3.write(stop_report(get(ARGS,1,"results/balance/stops"))))
end
