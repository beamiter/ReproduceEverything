# julia --startup-file=no --project=core benchmarks/bicycle_pullback.jl
using JuliaFun

# Direct chain rule, saving both analytic 3×3 matrices from each step.
function matrix_pullback(initial, controls, terminal, stages)
    steps = Vector{Tuple{Matrix{Float64},Matrix{Float64}}}(undef, length(controls))
    pose = initial
    for i in eachindex(controls)
        (; next, A, B) = bicycle_step_jacobian(pose, controls[i]...)
        steps[i] = (A, B)
        pose = next
    end
    out = similar(controls)
    λ = collect(terminal)
    if stages !== nothing
        λ .+= stages[end]
    end
    for i in reverse(eachindex(steps))
        A, B = steps[i]
        out[i] = NTuple{3,Float64}(B' * λ)
        λ = A' * λ
        if stages !== nothing
            λ .+= stages[i]
        end
    end
    return (; final=pose, initial=NTuple{3,Float64}(λ), controls=out)
end

function measure(label, run)
    run()
    times = [@elapsed run() for _ in 1:31]
    bytes = @allocated run()
    println(label, " median_ms=", 1000 * sort!(times)[16], " allocated_bytes=", bytes)
end

function benchmark(initial, controls, stage_gradients)
    seed = (0.3, -0.2, 0.5)
    out = similar(controls)
    reference = matrix_pullback(initial, controls, seed, stage_gradients)
    result = bicycle_rollout_pullback(initial, controls, seed; stage_gradients)
    @assert result == bicycle_rollout_pullback!(out, initial, controls, seed; stage_gradients)
    @assert reference.final == result.final
    error = maximum(abs, result.initial .- reference.initial)
    for i in eachindex(controls)
        error = max(error, maximum(abs, result.controls[i] .- reference.controls[i]))
    end
    @assert error < 1e-9
    println("Julia=", VERSION, " threads=", Threads.nthreads(), " n=", length(controls),
            " stage_costs=", stage_gradients !== nothing, " max_abs_error=", error)
    measure("step matrices", () -> matrix_pullback(initial, controls, seed, stage_gradients))
    measure("pullback", () -> bicycle_rollout_pullback(initial, controls, seed; stage_gradients))
    measure("pullback!", () -> bicycle_rollout_pullback!(out, initial, controls, seed; stage_gradients))
end

let n = 10_000
    initial = (2.0, -0.3, 0.1)
    controls = [(0.3sin(i/25), 4.0 + sin(i/40), 0.01) for i in 1:n]
    benchmark(initial, controls, nothing)
    # Add half the mean squared lateral offset. Prepare the input gradients
    # outside the timed section to isolate the derivative propagation cost.
    path = bicycle_rollout(initial, controls)
    benchmark(initial, controls, [(0., y / length(path), 0.) for (_, y, _) in path])
end
