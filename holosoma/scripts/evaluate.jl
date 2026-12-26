using Holosoma, JSON3, LinearAlgebra
BLAS.set_num_threads(1)
const SCHEDULE = [(50,[0.,0.,0.]), (250,[.5,0.,0.]), (350,[0.,.25,0.]),
                  (500,[.35,0.,.4]), (600,[-.3,0.,0.]), (700,[0.,0.,0.])]
velocity(t) = last(first(pair for pair in SCHEDULE if t < pair[1]))
function evaluate(dir)
    ispath(dir) && error("choose a new output directory")
    mkpath(dir)
    results = NamedTuple[]
    for name in POLICIES
        p = load_policy(name)
        s = Simulator(p)
        dance = Holosoma.tracking(p)
        try
            run = open(joinpath(dir,"$name.jsonl"),"w") do io
                function record(t,x,cmd,out,next)
                    ref = dance ? reference(p,t) : nothing
                    println(io,JSON3.write((;t,x,cmd,out...,ref)))
                end
                rollout(s;steps=dance ? size(p.clip,2) : SCHEDULE[end][1],
                        command=dance ? (t->Holosoma.ZERO_CMD) : velocity,record)
            end
            push!(results,run)
            println(JSON3.write(run))
            flush(stdout)
        finally
            close(s)
        end
    end
    summary = (physics_hz=200,policy_hz=50,commands=SCHEDULE,results)
    write(joinpath(dir,"simulation.json"),JSON3.write(summary)*"\n")
    all(r -> !r.fell && r.steps == r.requested,results) || error("incomplete rollout")
end
length(ARGS) == 1 || error("evaluate.jl NEW_OUTPUT_DIR")
evaluate(ARGS[1])
