# Run: julia --startup-file=no --project=core benchmarks/sampler.jl
# Both implementations execute in this process on exactly the same inputs.
using JuliaFun
using Statistics
using Printf

const BASELINE = "16404ed96283379f67693bb27411867f05fcdb49"
const ROOT = normpath(joinpath(@__DIR__, ".."))
source = read(Cmd(["git", "-C", ROOT, "show", "$BASELINE:constraints_sampler.jl"]), String)
first_function = first(findfirst("function revise_id", source))
last_function = first(findfirst("function generate_constraints", source))
legacy = Module(:LegacySampler)
Core.eval(legacy, :(using LinearAlgebra))
Base.include_string(legacy, source[first_function:prevind(source, last_function)], "baseline_sampler.jl")

# Exactly collinear input ensures both algorithms select identical segments.
# It avoids comparing time for different answers on the known faulty cases.
xs = collect(range(0.0, 200.0; length=1001))
ys = zeros(length(xs))
states = [[x, 0.3, 0.0] for x in range(80.02, 197.98; length=256)]
old = legacy.get_line_segments_points(xs, ys, states)
new = get_line_segments_points(xs, ys, states)
old == new || error("benchmark requires identical results")

function measure(f, xs, ys, states; repetitions=15)
    for _ in 1:3
        f(xs, ys, states) # compile and warm both implementations
    end
    times, bytes = Float64[], Int[]
    for _ in 1:repetitions
        GC.gc()
        sample = @timed f(xs, ys, states)
        push!(times, sample.time)
        push!(bytes, sample.bytes)
    end
    return median(times), Int(median(bytes))
end

old_time, old_bytes = measure(legacy.get_line_segments_points, xs, ys, states)
new_time, new_bytes = measure(get_line_segments_points, xs, ys, states)
println("baseline_sha=$BASELINE")
println("julia_version=$VERSION threads=$(Threads.nthreads()) cpu=$(Sys.CPU_NAME)")
println("vertices=$(length(xs)) states=$(length(states)) repetitions=15 statistic=median warmup=3")
println("outputs_identical=$(old == new)")
@printf("baseline_seconds=%.9f baseline_bytes=%d\n", old_time, old_bytes)
@printf("upgraded_seconds=%.9f upgraded_bytes=%d\n", new_time, new_bytes)
@printf("time_ratio_baseline_over_upgraded=%.3f allocation_reduction_percent=%.3f\n",
        old_time / new_time, 100 * (1 - new_bytes / old_bytes))
println("Scope: one CPU boundary-sampling fixture; no solver, training, or GPU performance claim.")

# Correctness differences are reported separately from the timing fixture.
ux, uy = [0., 100., 50., 50.], [0., 0., 10., 11.]
q = [[50., 1., 0.]]
println("unequal_segments_baseline=", legacy.get_line_segments_points(ux, uy, q; l=0.)[1][1])
println("unequal_segments_upgraded=", get_line_segments_points(ux, uy, q; l=0.)[1][1])
println("expected_closest_segment=[0, 0, 100, 0, 100]")
