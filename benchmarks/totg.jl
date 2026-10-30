# Bounded CPU comparison of the TOTG multi-start Newton solver; no saved data required.
# Run: JULIA_NUM_THREADS=1 julia --startup-file=no --project=traj benchmarks/totg.jl
# Quick path/semantics check: append --smoke (fewer problems, one measurement).
# The reference keeps the pre-Batch-H inner loop (commit 95b6c9a): residuals through a
# freshly allocated Profile and knot vector, a knot-vector Jacobian with per-column
# re-propagation, and `(J + 1e-8 I) \ r` on collected residual tuples. It calls the
# module's current case residuals, so both paths solve the same equations and must
# return bit-identical phase times. Results are local timing observations.
using LinearAlgebra: norm, I
using Random, Statistics
include(joinpath(@__DIR__, "..", "traj", "traj_final.jl"))
using .JuliaFunTraj
const JT = JuliaFunTraj
const NP = JT.N_PHASES

function previous_profile_residuals(times, s0, sf, lim, case, jerks)
    pr = Profile(times, jerks)
    knots = JT.integrate_profile(s0, pr)
    sN = knots[end]
    c1, c2, c3 = JT.case_residuals(case, knots, times, lim, jerks[1] < 0 ? -1 : 1)
    return (sN.p - sf.p, sN.v - sf.v, sN.a - sf.a, knots[4].a, c1, c2, c3)
end

function previous_sens_after_phase(k_end, k_var, times, knots, jerks)
    T = eltype(times)
    k_var > k_end && return zero(T), zero(T), zero(T)
    pk, tk, jk = knots[k_var], times[k_var], jerks[k_var]
    dp = pk.v + tk * pk.a + (tk * tk) * jk / 2
    dv = pk.a + tk * jk
    da = jk
    for i in (k_var + 1):k_end
        ti = times[i]
        dp, dv, da = (dp + ti * dv + (ti * ti) / 2 * da, dv + ti * da, da)
    end
    return dp, dv, da
end

function previous_analytic_jacobian!(J::Matrix{T}, times, s0, sf, lim, case, jerks) where {T}
    knots = Vector{PVA{T}}(undef, NP + 1)
    knots[1] = s0
    p, v, a = s0.p, s0.v, s0.a
    for i in 1:NP
        p, v, a = JT.step_pva(p, v, a, jerks[i], times[i])
        knots[i + 1] = PVA{T}(p, v, a)
    end
    r0 = previous_profile_residuals(times, s0, sf, lim, case, jerks)
    for k in 1:NP
        tk, jk, pk = times[k], jerks[k], knots[k]
        dp = pk.v + tk * pk.a + (tk * tk) * jk / 2
        dv = pk.a + tk * jk
        da = jk
        for i in (k + 1):NP
            ti = times[i]
            dp, dv, da = (dp + ti * dv + (ti * ti) / 2 * da, dv + ti * da, da)
        end
        J[1, k], J[2, k], J[3, k] = dp, dv, da
        J[4, k] = previous_sens_after_phase(3, k, times, knots, jerks)[3]
        da1 = previous_sens_after_phase(1, k, times, knots, jerks)[3]
        dv3 = previous_sens_after_phase(3, k, times, knots, jerks)[2]
        da5 = previous_sens_after_phase(5, k, times, knots, jerks)[3]
        J[5, k], J[6, k], J[7, k] = JT._case_residual_derivs(case, k, da1, dv3, da5)
    end
    return r0
end

function previous_newton_solve_case(s0::PVA{T}, sf, lim, case, polarity; max_iter = 40, t0) where {T}
    jerks = JT.jerk_program(polarity, lim)
    t = JT.project_nonnegative!(Vector{T}(t0))
    J = Matrix{T}(undef, NP, NP)
    best_t = copy(t)
    best_res = typemax(T)
    for _ in 1:max_iter
        r = collect(previous_analytic_jacobian!(J, t, s0, sf, lim, case, jerks))
        res = norm(r)
        if res < best_res
            best_res = res
            best_t .= t
        end
        res < JT.RES_TOL && break
        δ = try
            (J + T(1e-8) * I) \ r
        catch
            break
        end
        α = one(T)
        accepted = false
        for _ in 1:8
            trial = JT.project_nonnegative!(t .- α .* δ)
            r_trial = norm(collect(previous_profile_residuals(trial, s0, sf, lim, case, jerks)))
            if r_trial < res
                t .= trial
                accepted = true
                break
            end
            α *= T(0.5)
        end
        accepted || break
    end
    return best_t
end

# Both paths run the same 8 cases × 2 polarities × 5 seeds as `_solve_totg_newton`.
function seeds(s0::PVA{T}, sf, lim, case, pol) where {T}
    return (JT.initial_guess(s0, sf, lim, case, pol), fill(T(1e-3), NP), fill(T(0.05), NP),
            fill(T(0.2), NP), fill(T(1.0), NP))
end
function previous_multistart(problems)
    out = Vector{Vector{Float64}}()
    for (s0, sf, lim) in problems, case in 1:8, pol in (1, -1), seed in seeds(s0, sf, lim, case, pol)
        push!(out, previous_newton_solve_case(s0, sf, lim, case, pol; t0 = seed))
    end
    return out
end
function current_multistart(problems)
    out = Vector{Vector{Float64}}()
    for (s0, sf, lim) in problems, case in 1:8, pol in (1, -1), seed in seeds(s0, sf, lim, case, pol)
        tr, _ = JT.newton_solve_case(s0, sf, lim, case, pol; t0 = seed)
        push!(out, tr.profile.times)
    end
    return out
end

all(==("--smoke"), ARGS) || throw(ArgumentError("only --smoke is supported"))
const SMOKE = "--smoke" in ARGS
const NPROB = SMOKE ? 4 : 40
const SEED = 7
const WARMUPS = SMOKE ? 1 : 3
const REPEATS = SMOKE ? 1 : 10
rng = MersenneTwister(SEED)
problems = map(1:NPROB) do _
    vmax, amax, jmax = 0.5 + 4.5rand(rng), 0.5 + 4.5rand(rng), 1 + 19rand(rng)
    lim = Limits(vmax, -vmax * (0.5 + rand(rng)), amax, -amax * (0.5 + rand(rng)),
                 jmax, -jmax * (0.5 + rand(rng)))
    v0, a0 = (0.6rand(rng) - 0.3) * vmax, (0.6rand(rng) - 0.3) * amax
    feasibility_code(v0, a0, lim) == 0x00 || ((v0, a0) = (0.0, 0.0))
    (PVA(4rand(rng) - 2, v0, a0), PVA(4rand(rng) - 2, (0.6rand(rng) - 0.3) * vmax, 0.0), lim)
end
# `newton_solve_case` returns the best iterate's times, as the reference does.
previous_times, current_times = previous_multistart(problems), current_multistart(problems)
@assert length(previous_times) == length(current_times) == NPROB * 8 * 2 * 5
@assert all(previous_times .== current_times)
println("Julia=", VERSION, " threads=", Threads.nthreads(), " problems=", NPROB,
        " newton_solves=", length(current_times), " seed=", SEED, " warmups=", WARMUPS,
        " repeats=", REPEATS, " statistic=median workload=general asymmetric limits")
println("bitwise_identical_phase_times=true")
for (name, run) in (("previous_inner_loop", previous_multistart), ("current_inner_loop", current_multistart))
    for _ in 1:WARMUPS
        run(problems)
    end
    local timings = [@elapsed run(problems) for _ in 1:REPEATS]
    local bytes = @allocated run(problems)
    println(name, " median_ms=", round(1000median(timings); digits = 3), " allocated_bytes=", bytes)
end
