"""
    evaluate_library!(env, policy, library)

Reset a dedicated simulator to frame one of every clip. Each clip has
equal weight regardless of duration. A failure on the final step still
counts as a failure. Each return includes the entire requested horizon
in its denominator, even if a simulation terminates early.
"""
function evaluate_library!(env, policy::Policy, library::SM.MotionLibrary)
    evaluations = [evaluate!(env, policy, library; clip=i) for i in eachindex(library.clips)]
    all(e -> isfinite(e.normalized_return), evaluations) ||
        throw(DomainError(evaluations, "non-finite tracking return"))
    completed = count(e -> !e.failed, evaluations)
    mean_return = mean(e -> Float64(e.normalized_return), evaluations)
    worst_return = minimum(e -> e.normalized_return, evaluations)
    mean_completion = mean(e -> e.steps / e.requested, evaluations)
    return (; completed, mean_return, worst_return, mean_completion, evaluations)
end

# Prefer full clips over short-lived peaks. Strict comparison retains the
# earliest candidate in a tie. Never compare scores on different horizons.
function _prefer_candidate(candidate, incumbent)
    same_plan(e) = (e.clip, e.start, e.requested)
    same_plan.(candidate.evaluations) == same_plan.(incumbent.evaluations) ||
        throw(ArgumentError("incompatible tracking evaluation plans"))
    rank(s) = (s.completed, s.mean_return, s.worst_return, s.mean_completion)
    return rank(candidate) > rank(incumbent)
end
