# Compare the two controllers on identical tasks and starts. This audit
# reads recorded outcomes only, and excludes the repeated seed-1 resets.
using JSON3
using Statistics: mean

function recovery_index(report)
    report.seeds>=2 || throw(ArgumentError("expected perturbed starts"))
    seen = Dict{Tuple{String,Int,String},Any}()
    for row in report.rows
        k = (row.name,row.seed,row.mode)
        1 <= row.seed <= report.seeds || throw(ArgumentError("invalid seed in $k"))
        haskey(seen,k) && throw(ArgumentError("duplicate trial $k"))
        seen[k] = row
    end
    names = unique(first(id) for id in keys(seen))
    modes = unique(last(id) for id in keys(seen))
    length(names)==6 && length(seen)==6*report.seeds*length(modes) ||
        throw(ArgumentError("expected all six starts per seed and task"))
    seen
end

function recovery_summary(rows,limit)
    upright = filter(r->isnothing(r.fall),rows)
    (;passed=count(r->r.passed,rows),falls=length(rows)-length(upright),
      falls_after_restart=count(r->!isnothing(r.fall) && length(get(r,:segments,()))>=2,rows),
      upright_over_limit=count(r->r.max_lateral>limit,upright),
      mean_peak_lateral=mean(r.max_lateral for r in rows),
      max_lateral=maximum(r.max_lateral for r in rows))
end

function compare_recovery(before,after;seeds=2:before.seeds)
    for key in (:seeds,:rules,:perturbations,:schedule,:plans)
        get(before,key,nothing)==get(after,key,nothing) ||
            throw(ArgumentError("incompatible reports: $key"))
    end
    !isempty(seeds) && all(s->2<=s<=before.seeds,seeds) ||
        throw(ArgumentError("choose perturbation seeds within the reports"))
    a,b = recovery_index(before),recovery_index(after)
    keys(a)==keys(b) || throw(ArgumentError("different starts or tasks"))
    for k in keys(a)
        get(a[k],:walks,nothing)==get(b[k],:walks,nothing) ||
            throw(ArgumentError("different walking durations in $k"))
    end
    function paired(mode)
        ids = sort!([k for k in keys(a) if k[2] in seeds && k[3]==mode])
        limit = before.rules.max_lateral
        old = recovery_summary([a[k] for k in ids],limit)
        new = recovery_summary([b[k] for k in ids],limit)
        both = count(k->a[k].passed && b[k].passed,ids)
        (;episodes=length(ids),old,new,both,improved=new.passed-both,regressed=old.passed-both)
    end
    modes = sort!(unique(last(k) for k in keys(a)))
    (;(Symbol(m)=>paired(m) for m in modes)...)
end

function recovery_report(dir)
    previous = dirname(abspath(dir))
    function pair(oldfile,file;local_baseline=false)
        before = JSON3.read(read(joinpath(local_baseline ? dir : previous,oldfile)))
        after = JSON3.read(read(joinpath(dir,file)))
        before,after
    end
    balance = pair("balance.json","balance.json")
    stress = pair("stress.json","stress.json")
    timing = pair("restart-timing.json","timing.json")
    endurance = pair("previous-endurance.json","endurance.json";local_baseline=true)
    for i in 1:2
        all(p->p[i].policy_sha256==balance[i].policy_sha256,(stress,timing,endurance)) ||
            throw(ArgumentError("controller changed between suites"))
    end
    (;before=balance[1].policy_sha256,after=balance[2].policy_sha256,
      balance=compare_recovery(balance...),stress=compare_recovery(stress...),
      timing=compare_recovery(timing...),endurance=compare_recovery(endurance...))
end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)<=1 || error("usage: compare_recovery.jl [results/balance/recovery]")
    println(JSON3.write(recovery_report(get(ARGS,1,"results/balance/recovery"))))
end
