using TDMPC2, JSON3
const root = joinpath(@__DIR__,"..")
const runs = joinpath(root,"runs")

function report()
    data = Dict{String,Any}()
    rows = ["task,controller,seed,steps,return"]
    for mode in ("prior","small","full")
        dir = joinpath(runs,mode*"_500")
        isdir(dir) || continue
        for file in sort(readdir(dir;join=true))
            endswith(file,".json") || continue
            ep = JSON3.read(read(file))
            t = ControlTask(ep.task)
            key = ep.model==ep.task ? "single" : ep.model
            id = mode=="prior" ? key : key*"_"*mode
            label = "$(t.name)/$(ep.seed)/$id"
            haskey(data,label) && error("Duplicate episode $label")
            length(ep.poses)==501 && length(ep.rewards)==length(ep.actions)==500 ||
                error("Incomplete episode $label")
            abs(sum(ep.rewards)-ep.score)<1e-8 || error("Wrong return for $label")
            data[label] = (;p=[round.(a;digits=4) for a in ep.poses],
                            a=[round.(a;digits=3) for a in ep.actions],
                            r=round.([0;cumsum(collect(ep.rewards))];digits=4))
            push!(rows,join((t.name,id,ep.seed,ep.steps,ep.score),','))
        end
    end
    isempty(data) && error("Run scripts/evaluate.jl first with 500 steps")
    source = read(joinpath(@__DIR__,"report.html"),String)
    write(joinpath(runs,"report.html"),replace(source,"__EPISODES__"=>JSON3.write(data)))
    write(joinpath(runs,"returns.csv"),join(rows,'\n')*"\n")
    println("Saved $(length(data)) episodes in runs/report.html and runs/returns.csv")
end
report()
