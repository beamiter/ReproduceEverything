# Closed-loop cross-entropy method (CEM) on the output bias. The distribution
# lives in joint radians. All candidates refer to the same starting policy.
function _cem_update(elite, spread, floor)
    center = vec(mean(elite; dims=2))
    # Maximum likelihood diagonal variance with a smoothed update. Keep
    # exploring even if several selected candidates met the same bound.
    variance = vec(mean(abs2, elite .- center; dims=2))
    return center, max.(floor, sqrt.(0.5f0 .* (spread.^2 .+ variance)))
end

"""
    cem_refine!(env, policy, library; generations=8, population=16, elites=4,
                sigma=0.025, limit=0.08, rng=MersenneTwister(215))

Evaluate a diagonal Gaussian population on full training clips. Optimize
only the final decoder bias, with per-joint offsets bounded by `limit`
radians before clipping. Rank completed clips first, then normalized return
as in checkpoint selection. Test each new elite mean as well. Retain the
original on ties. The simulator is reset repeatedly, the input policy and
its feature statistics stay frozen. Use a dedicated deterministic simulator.

Return a deployable policy, its offsets in radians, before/after training
scores and a per-generation history. Evaluate held-out clips separately.
"""
function cem_refine!(env, policy::Policy, library::SM.MotionLibrary;
                     generations::Int=8, population::Int=16, elites::Int=4,
                     sigma::Real=0.025, limit::Real=0.08, rng::AbstractRNG=MersenneTwister(215))
    generations >= 1 && 2 <= elites < population ||
        throw(ArgumentError("expected positive generations and 2 ≤ elites < population"))
    initial, bound = Float32(sigma), Float32(limit)
    !(sigma isa Bool || limit isa Bool) && isfinite(bound^2) &&
        0 < initial <= bound && initial/10f0 > 0 ||
        throw(ArgumentError("expected finite 0 < sigma ≤ limit in radians"))
    task = env.task
    _check_distill_policy(policy, task)
    size(first(library.clips), 1) == SM.state_dim(task) ||
        throw(DimensionMismatch("reference state width does not match task"))
    scale = task.action_scale
    all(x -> isfinite(x) && x > 0 && isfinite(bound/x), scale) ||
        throw(ArgumentError("expected positive, finite joint scales"))
    trial = deepcopy(policy)
    bias = vec(last(values(trial.base.parameters.decoder)).bias)
    base = copy(bias)
    length(base) == task.joints || throw(DimensionMismatch("decoder bias width"))
    set_offset!(x) = (bias .= base .+ x ./ scale)
    before = evaluate_library!(env, trial, library)
    best = before
    offset = zeros(Float32, task.joints)
    center = copy(offset)
    spread = fill(initial, task.joints)
    history = NamedTuple[]
    for generation in 1:generations
        samples = clamp.(center .+ spread .* randn(rng, Float32, task.joints, population),
                         -bound, bound)
        scores = map(eachcol(samples)) do sample
            set_offset!(sample)
            evaluate_library!(env, trial, library)
        end
        order = sortperm(scores; lt=_prefer_candidate)
        center, spread = _cem_update(samples[:, order[1:elites]], spread, initial/10f0)
        clamp!(center, -bound, bound)
        set_offset!(center)
        average = evaluate_library!(env, trial, library)
        winner = first(order)
        if _prefer_candidate(scores[winner], best)
            best = scores[winner]
            offset .= samples[:, winner]
        end
        if _prefer_candidate(average, best)
            best = average
            offset .= center
        end
        push!(history, (; generation, completed=best.completed, mean_return=best.mean_return,
            best_sample_return=scores[winner].mean_return, center_return=average.mean_return,
            mean_sigma=mean(spread)))
    end
    set_offset!(offset)
    return (; policy=trial, offset, before, after=best, history)
end
