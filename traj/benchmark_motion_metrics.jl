# Rolling one-second RMS over a three-axis, 24-second waypoint plan.
include("traj_final.jl")
using .JuliaFunTraj

function motion_plan()
    grid = JerkBasis(8, 1.)
    function waypoint(t)
        return map([.4,.7,1.1]) do w
            PVA(sin(w*t), w*cos(w*t), -w^2*sin(w*t))
        end
    end
    return [jerk_plan(grid, waypoint(t), waypoint(t+1)) for t in 0:23]
end

rolling(source, starts) = [motion_metrics(source; t_start=t, t_stop=t+1) for t in starts]

adjacent(index, edges) = motion_metrics(index, edges)
scalar_adjacent(index, edges) = [motion_metrics(index; t_start=a, t_stop=b)
                                 for (a,b) in zip(edges, Iterators.drop(edges,1))]

function measure(f, args...)
    # Warm up, then report the median of five runs. Timing includes GC.
    f(args...)
    times = Float64[]
    bytes = Int[]
    for _ in 1:5
        sample = @timed f(args...)
        push!(times, sample.time*1000)
        push!(bytes, sample.bytes)
    end
    return (ms=sort!(times)[3], bytes=sort!(bytes)[3])
end

function run_benchmark()
    plan = motion_plan()
    index = MotionMetricIndex(plan)
    starts = 0.:.1:23. # Includes both exact switches and off-grid windows.
    @assert rolling(plan, starts) == rolling(index, starts)
    build = measure(MotionMetricIndex, plan)
    direct = measure(rolling, plan, starts)
    indexed = measure(rolling, index, starts)
    println("Julia $VERSION, threads=$(Threads.nthreads()), windows=$(length(starts))")
    println("index footprint=$(Base.summarysize(index)) bytes")
    println("construction=$build")
    println("direct=$direct")
    println("indexed=$indexed")
    println("query speedup=$(direct.ms/indexed.ms)")
    edges = collect(range(0., Float64(index.duration), length=1001))
    @assert adjacent(index, edges) == scalar_adjacent(index, edges)
    @assert adjacent(index, edges) == [motion_metrics(plan; t_start=a, t_stop=b)
                                      for (a,b) in zip(edges, edges[2:end])]
    scalar = measure(scalar_adjacent, index, edges)
    batch = measure(adjacent, index, edges)
    println("adjacent windows=$(length(edges)-1)")
    println("adjacent scalar=$scalar")
    println("adjacent batch=$batch")
    println("adjacent speedup=$(scalar.ms/batch.ms)")
end

run_benchmark()
