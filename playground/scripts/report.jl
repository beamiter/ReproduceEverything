# Generate an offline comparison from the per-step Julia logs and upstream metrics.
using LinearAlgebra
import JSON3

const package = dirname(@__DIR__)
const folder = isempty(ARGS) ? joinpath(package, "traces") : abspath(only(ARGS))
readjson(path) = JSON3.read(read(path, String))
measured = readjson(joinpath(folder, "evaluation.json")).results
official = readjson(joinpath(package, "results", "upstream.json")).runs

function signals(name, run)
    data = readjson(joinpath(folder, "$(name)_$(run).json"))
    if name == :leap_reorient
        goal = collect(data.goal)
        return [[2acos(clamp(abs(dot(goal, normalize(collect(q[end-3:end])))), 0, 1)),
                 q[end-4]] for q in data.qpos]
    end
    [[q[1], q[2], atan(2(q[4]*q[7]+q[5]*q[6]), 1-2(q[6]^2+q[7]^2)), q[3]] for q in data.qpos]
end

series = Dict(r => Dict(k => signals(r, k) for k in keys(v.runs)) for (r, v) in measured)
template = read(joinpath(@__DIR__, "report.html"), String)
json = JSON3.write((; measured, official, series))
output = joinpath(folder, "PlaygroundSim.html")
write(output, replace(template, "__LOGS__" => replace(json, "<" => "\\u003c")))
println(output)
