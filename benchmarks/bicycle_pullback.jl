# julia --startup-file=no --project=core benchmarks/bicycle_pullback.jl
using JuliaFun

# Direct chain rule, saving both analytic 3×3 matrices from each step.
function matrix_pullback(initial, controls, terminal)
    steps = Vector{Tuple{Matrix{Float64},Matrix{Float64}}}(undef, length(controls))
    pose = initial
    for i in eachindex(controls)
        (; next, A, B) = bicycle_step_jacobian(pose, controls[i]...)
        steps[i] = (A, B)
        pose = next
    end
    out = similar(controls)
    λ = collect(terminal)
    for i in reverse(eachindex(steps))
        A, B = steps[i]
        out[i] = NTuple{3,Float64}(B' * λ)
        λ = A' * λ
    end
    return (; final=pose, initial=NTuple{3,Float64}(λ), controls=out)
end

function measure(label, run)
    run()
    times = [@elapsed run() for _ in 1:31]
    bytes = @allocated run()
    println(label, " median_ms=", 1000 * sort!(times)[16], " allocated_bytes=", bytes)
end

function benchmark(n)
    initial = (2.0, -0.3, 0.1)
    controls = [(0.3sin(i/25), 4.0 + sin(i/40), 0.01) for i in 1:n]
    seed = (0.3, -0.2, 0.5)
    out = similar(controls)
    reference = matrix_pullback(initial, controls, seed)
    result = bicycle_rollout_pullback(initial, controls, seed)
    @assert result == bicycle_rollout_pullback!(out, initial, controls, seed)
    @assert reference.final == result.final
    error = maximum(abs, result.initial .- reference.initial)
    for i in eachindex(controls)
        error = max(error, maximum(abs, result.controls[i] .- reference.controls[i]))
    end
    @assert error < 1e-9
    println("Julia=", VERSION, " threads=", Threads.nthreads(), " n=", n, " max_abs_error=", error)
    measure("step matrices", () -> matrix_pullback(initial, controls, seed))
    measure("pullback", () -> bicycle_rollout_pullback(initial, controls, seed))
    measure("pullback!", () -> bicycle_rollout_pullback!(out, initial, controls, seed))
end

benchmark(10_000)
