include("traces.jl")
function compare(dir,model)
    rows = json(joinpath(dir,"$model.json"))
    ref = json(joinpath(dir,"python","$model.json"))
    seeds = [r.seed for r in rows]
    @assert !isempty(rows) && allunique(seeds) && seeds == [r.seed for r in ref]
    disagreements = [a.seed for (a,b) in zip(rows,ref) if a.success != b.success]
    summary = (; count=length(rows), steps=sum(r.steps for r in rows),
               julia=count(r->r.success,rows), python=count(r->r.success,ref),
               different_outcomes=disagreements,
               same_peak=count(a.peak == b.peak for (a,b) in zip(rows,ref)),
               mean_step_difference=sum(abs(a.steps-b.steps) for (a,b) in zip(rows,ref))/length(rows),
               peaks=[count(r->r.peak==k,rows) for k in 0:4])
    legacy_path = joinpath(dir,"legacy","$model.json")
    if isfile(legacy_path)
        older = json(legacy_path)
        current = Dict(r.seed=>r.success for r in rows)
        @assert allunique(r.seed for r in older)
        legacy = (; count=length(older), steps=sum(r.steps for r in older),
                    v237=count(r->r.success,older), v337=count(r->current[r.seed],older),
                    different_outcomes=[r.seed for r in older if r.success != current[r.seed]])
        summary = (;summary..., legacy)
    end
    println(model," ",summary)
    summary
end

dir = isempty(ARGS) ? RESULTS : only(ARGS)
out = Dict(model=>compare(dir,model) for model in MODELS)
if dir != RESULTS
    open(joinpath(dir,"comparison.json"),"w") do io
        JSON3.pretty(io,out)
        println(io)
    end
end
