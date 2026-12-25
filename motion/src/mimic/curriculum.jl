function _curriculum_weights(difficulty, share)
    total = sum(difficulty)
    n = length(difficulty)
    total == 0 && return fill(1/n, n)
    return share/n .+ (1-share) .* difficulty ./ total
end

"""
    refresh_curriculum!(tracker, env; uniform_share=0.2)

Replay each **training** clip from frame one in a dedicated simulator.
NablaMimic uses the online policy so deployment averaging cannot change
the reset distribution. Other recipes use their deployed policy.
Use between training iterations of
a tracker created with `balance_clips=true`. Existing streams keep their
state until the next reset. No validation clip is used for this update.

Difficulty is the shortfall of the full-horizon return clipped to [0,1],
plus one for a failed rollout, even on its last step. Each clip gets at
least `uniform_share / nclips` of the next reset probability. Split the
remainder in proportion to difficulty, falling back to uniform if all
clips are perfect. Within each clip the existing bin sampler is unchanged.
"""
function refresh_curriculum!(t::Tracker, env; uniform_share::Real=0.2)
    t.recipe.balance_clips || throw(ArgumentError("adaptive resets require balance_clips=true"))
    any(e -> e === env, t.collector.envs) &&
        throw(ArgumentError("curriculum evaluation needs its own simulator"))
    share = Float64(uniform_share)
    !(uniform_share isa Bool) && 0 < share <= 1 ||
        throw(ArgumentError("uniform_share must be in (0, 1]"))
    snapshot = deploy(t; online=t.recipe.name === :nablamimic)
    result = evaluate_library!(env, snapshot, t.core.library)
    difficulty = [1.0 - clamp(Float64(e.normalized_return),0.0,1.0) + e.failed
                  for e in result.evaluations]
    probabilities = _curriculum_weights(difficulty, share)
    # Commit only after every rollout succeeds or records a valid failure.
    copyto!(resize!(t.bins.clip_weights,length(probabilities)), probabilities)
    return (; result.evaluations, difficulty, probabilities)
end
