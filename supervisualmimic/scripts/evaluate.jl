# Example: julia -t 3 --project=. scripts/evaluate.jl singles commander runs/singles.json
using SuperVisualMimic, JSON3, LinearAlgebra, Serialization
BLAS.set_num_threads(1)

function evaluate(selection, mode, output; seed=1)
    tables = load_tables()
    function choose(course)
        n = length(course.obstacles)
        selection == "all" && return true
        selection == "obstacles" && return n > 0
        selection == "singles" && return n == 1
        selection == "courses" && return n > 1
        course.name == selection
    end
    courses = filter(choose, tables.courses)
    isempty(courses) && error("no matching course, select singles, courses, obstacles, all or a course name")
    results = Vector{NamedTuple}(undef,length(courses))
    workers = min(Threads.nthreads(),length(courses))
    # Deserialize only a locally trained policy explicitly selected by the user.
    model = get(ENV,"SVM_LOCAL_POLICY","")
    policy = isempty(model) ? load_policy(joinpath(SuperVisualMimic.asset_root(),"policy.f32.onnx")) :
                              deserialize(model)
    output_lock = ReentrantLock()
    jobs = Channel{Int}(length(courses))
    foreach(i -> put!(jobs,i), eachindex(courses))
    close(jobs)
    @sync for _ in 1:workers
        Threads.@spawn begin
            p = Player(;policy)
            try
                for i in jobs
                    r = play!(p,tables,courses[i]; mode,seed)
                    results[i] = r
                    lock(output_lock) do
                        println(JSON3.write(r))
                        flush(stdout)
                    end
                end
            finally
                close(p)
            end
        end
    end
    stats = (; selection, mode, seed, variant=tables.variant, episodes=length(results),
             steps=sum(r.steps for r in results), crossed=sum(r.crossed for r in results),
             obstacles=sum(r.obstacles for r in results), demo_ok=count(r -> r.demo_ok,results),
             complete=count(r -> r.complete,results))
    mkpath(dirname(abspath(output)))
    write(output,JSON3.write((;stats,results))*"\n")
    println(JSON3.write(stats))
end
evaluate(get(ARGS,1,"low_step__forward_walk0.8s_step0s"), Symbol(get(ARGS,2,"commander")),
         get(ARGS,3,"runs/results.json"); seed=parse(Int,get(ARGS,4,"1")))
