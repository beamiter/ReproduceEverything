# Compare two balance_timing.jl runs with and without post-brake dwell.
# This file only needs JSON3. No checkpoint, simulation or clip assets.
using JSON3

function timing_index(report)
    index = Dict{Tuple{String,Int},eltype(report.rows)}()
    for r in report.rows
        key = (r.name,r.seed)
        haskey(index,key) && throw(ArgumentError("duplicate trial $key"))
        r.mode == "timing" && length(r.walks) == 2 && 1 <= r.seed <= report.seeds ||
            throw(ArgumentError("invalid timing trial $key"))
        index[key] = r
    end
    names = unique(first(k) for k in keys(index))
    length(names)==6 && length(index)==6*report.seeds ||
        throw(ArgumentError("expected six clips per seed"))
    index
end

function timing_outcome(row,schedule,limit)
    if !isnothing(row.fall)
        t = row.fall - schedule.stand
        t <= 0 && return :stand
        t <= row.walks[1] && return :walk1
        t -= row.walks[1] + schedule.stop
        t <= 0 && return :stop1
        return t <= row.walks[2] ? :walk2 : :stop2
    end
    row.passed && return :passed
    row.max_lateral > limit ? :lateral : :other
end

"""Pair complete timing reports by clip and seed, irrespective of file order."""
function compare_timing(base,held;seeds=2:base.seeds)
    for k in (:policy_sha256,:seeds,:rules,:perturbations,:schedule,:tracking)
        haskey(base,k) && haskey(held,k) && base[k] == held[k] ||
            throw(ArgumentError("missing or mismatched $k"))
    end
    base.dwell == 0 && held.dwell > 0 || throw(ArgumentError("expected baseline then dwell"))
    !isempty(seeds) && all(s->1 <= s <= base.seeds,seeds) ||
        throw(ArgumentError("seed selection outside the reports"))
    a,b = timing_index(base),timing_index(held)
    keys(a) == keys(b) || throw(ArgumentError("mismatched clip or seed"))
    first_leg(r) = isempty(r.segments) ? nothing : first(r.segments)
    for k in keys(a)
        a[k].walks == b[k].walks || throw(ArgumentError("mismatched walk durations for $k"))
        first_leg(a[k]) == first_leg(b[k]) || throw(ArgumentError("mismatched first leg for $k"))
    end
    ids = sort!([k for k in keys(a) if k[2] in seeds])
    function outcomes(index)
        rows = [timing_outcome(index[k],base.schedule,base.rules.max_lateral) for k in ids]
        (;(s=>count(==(s),rows) for s in (:passed,:stand,:walk1,:stop1,:walk2,:stop2,:lateral,:other))...)
    end
    both = count(k->a[k].passed && b[k].passed,ids)
    baseline,settled = outcomes(a),outcomes(b)
    paired = (;both,baseline_only=baseline.passed-both,settled_only=settled.passed-both,
              neither=length(ids)-baseline.passed-settled.passed+both)
    delays = [b[k].delayed for k in ids if length(b[k].segments)==2]
    latency = (;restarts=length(delays),delayed=count(>(0),delays),
               mean_steps=isempty(delays) ? nothing : sum(delays)/length(delays),
               max_steps=isempty(delays) ? nothing : maximum(delays))
    # With 50 initial standing steps, the first forward request starts a
    # fresh stride. Group by planned wait to finish it, including early falls.
    period = base.tracking.period
    phases = map(0:5:period-1) do lo
        hi = min(lo+4,period-1)
        group = filter(k->lo <= mod(-a[k].walks[1],period) <= hi,ids)
        (;lo,hi,episodes=length(group),baseline=count(k->a[k].passed,group),
          settled=count(k->b[k].passed,group))
    end
    (;episodes=length(ids),dwell=held.dwell,baseline,settled,paired,latency,phases)
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS) in (2,4) || error("usage: compare_timing.jl baseline.json settled.json [first-seed last-seed]")
    a,b = map(p->JSON3.read(read(p)),ARGS[1:2])
    seeds = length(ARGS)==4 ? (parse(Int,ARGS[3]):parse(Int,ARGS[4])) : (2:a.seeds)
    println(JSON3.write(compare_timing(a,b;seeds)))
end
