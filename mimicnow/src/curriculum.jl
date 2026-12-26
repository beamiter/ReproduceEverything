# CPU implementation of MimicNow's wm_screen.py, failure_segment_reset.py and
# masked_reset.py. The caller supplies the world model and simulator transitions.
export Curriculum, ResetPlan, termination_margin, screen_clips!, review_posterior,
       segment_hazards, sample_reset, observe_step!, reference_clusters

"""Height and tilt errors in termination widths. Tilt is R[3,3], not an Euler angle."""
termination_margin(dz, dtilt) = max(abs(dz) / 0.25, abs(dtilt) / 0.8)

Base.@kwdef mutable struct _Segment
    tick::Int = 0
    failures::Float64 = 0   # includes fractional world-model misses
    visits::Float64 = 0
    deficit::Float64 = 0
    near::Float64 = 0
    falls::Float64 = 0      # actual simulator falls only
    full_steps::Float64 = 0 # episodes started at the first frame
    full_falls::Float64 = 0
    since_flag::Int = 100
    level::Int = 0          # 0 = not in the review levels
    level_falls::Int = 0
    safe_steps::Int = 0
    lo::Int = -1            # longest run-up passed
    hi::Int = 9             # shortest failed, or one past the 8-bin search limit
end

"""
    Curriculum(lengths; names=nothing, bin_frames=50, clusters=nothing, warmup=1000,
               review_share=0.6, reverse_share=0.2, review_capacity=1024, review_recent=3)

Each clip has local frames 1:length. Its final frame belongs to the last bin
and cannot be sampled for reset. Supply one cluster label per bin for
type-balanced base starts (uniform over bins if omitted). Names ending in
`_M` share exam flags and hazards with their original. Training only. Keep
evaluation rollouts separate and start them at frame 1.
"""
mutable struct Curriculum
    lengths::Vector{Int}
    bin_frames::Int
    first_bin::Vector{Int}
    clip::Vector{Int}
    twin::Vector{Int}
    groups::Vector{Vector{Int}}
    bins::Vector{_Segment}
    warmup::Int
    review_share::Float64
    reverse_share::Float64
    review_capacity::Int
    review_recent::Int
    flags::BitVector
    recent::Vector{BitVector}
    steps::Int
    cache_step::Int
    cache::Vector{Int}
    reverse_step::Int
    runups::Vector{Int}
    carried::Vector{Any}
end

function Curriculum(lengths::AbstractVector{<:Integer}; names=nothing, bin_frames::Int=50,
                    clusters=nothing, warmup::Int=1000, review_share=0.6, reverse_share=0.2,
                    review_capacity::Int=1024, review_recent::Int=3, carry_slots::Int=1 << 17)
    !isempty(lengths) && all(>=(2), lengths) || throw(ArgumentError("need at least two frames per clip"))
    minimum((bin_frames, review_capacity, review_recent, carry_slots)) > 0 && warmup >= 0 ||
        throw(ArgumentError("invalid bin size, review capacity, history, carry slots or warmup"))
    min(review_share, reverse_share) >= 0 && review_share + reverse_share <= 1 ||
        throw(ArgumentError("invalid mixture of review and reverse resets"))
    sizes = cld.(lengths .- 1, bin_frames)
    first_bin = cumsum(sizes) .- sizes .+ 1
    clip = [i for i in eachindex(lengths) for _ in 1:sizes[i]]
    n = length(clip)
    twin = collect(1:n)
    if names !== nothing
        length(names) == length(lengths) == length(unique(names)) ||
            throw(ArgumentError("provide a unique name for each clip"))
        index = Dict(name => i for (i, name) in enumerate(names))
        for (i, name) in enumerate(names)
            endswith(name, "_M") || continue
            j = get(index, chop(name; tail=2), 0)
            j == 0 && continue
            for (a, b) in ((i, j), (j, i)), offset in 0:sizes[a]-1
                twin[first_bin[a]+offset] = first_bin[b] + min(offset, sizes[b]-1)
            end
        end
    end
    groups = Vector{Int}[]
    if clusters !== nothing
        length(clusters) == n || throw(DimensionMismatch("need one cluster label per bin"))
        ids = Dict{Int,Int}()
        for (i, label) in enumerate(clusters)
            k = get!(ids, label) do
                push!(groups, Int[])
                length(groups)
            end
            push!(groups[k], i)
        end
    end
    Curriculum(collect(lengths), bin_frames, first_bin, clip, twin, groups, [_Segment() for _ in 1:n],
               warmup, review_share, reverse_share, review_capacity, review_recent, falses(n),
               BitVector[], 0, -1, Int[], -1, Int[], Any[nothing for _ in 1:min(n, carry_slots)])
end

# The terminal frame maps to the preceding bin even at exact one-second boundaries.
_bin(c, i, f) = c.first_bin[i] + (min(f, c.lengths[i]-1)-1) ÷ c.bin_frames
_bin_start(c, b) = 1 + (b - c.first_bin[c.clip[b]]) * c.bin_frames

# Lazy decay avoids touching every clip on each CPU simulator step.
function _evidence!(c, b)
    s = c.bins[b]
    if s.tick != c.steps
        d = 0.9995 ^ (c.steps - s.tick)
        s.failures *= d
        s.visits *= d
        s.deficit *= d
        s.near *= d
        s.falls *= d
        s.full_steps *= d
        s.full_falls *= d
        s.tick = c.steps
    end
    s
end

function _join!(s)
    if s.level == 0
        s.level = 1
        s.safe_steps = 0
    end
end

# Near-misses of the world model add hazard but never count as simulator falls.
function _screen_evidence!(c, bin_peak, failed, peak_frame, exam)
    flag = falses(length(c.bins))
    if exam
        for i in eachindex(failed)
            failed[i] && (flag[_bin(c, i, peak_frame[i])] = true)
        end
        flag = flag .| flag[c.twin]
    end
    learned = 0
    for (b, peak) in enumerate(bin_peak)
        s = _evidence!(c, b)
        s.failures += clamp(2peak - 1, 0, 1)
        if peak > 0.5 || bin_peak[c.twin[b]] > 0.5 || flag[b]
            s.since_flag = 0
            _join!(s)
        end
        if exam && !failed[c.clip[b]] && s.level == 2
            s.level = s.safe_steps = s.level_falls = 0
            learned += 1
        end
    end
    if exam
        push!(c.recent, flag)
        length(c.recent) > c.review_recent && popfirst!(c.recent)
        fill!(c.flags, false)
        for recent in c.recent
            c.flags .|= recent
        end
    end
    learned
end

"""
    screen_clips!(rollout, c; segment=500, runup=100, exam=true, threshold=0.6)
    screen_clips!(c, margins; body_errors=nothing, exam=true, threshold=0.6)

`rollout(clip, first_frame, last_frame)` starts the frozen controller and
world model from the reference at first_frame, with nominal physics and
fresh history. Return a pair of vectors, one termination margin and one
anchored RMS body-position error (metres) for each transition. It is OK
to return early on a predicted fall. Use `nothing` for omitted body errors.
The second form takes complete traces, one per clip, without splitting.

A margin above 1 ends that piece. Body error is sampled every fourth step,
starting at the first transition. Flag the bin of peak termination risk
when peak risk + peak sampled body error / 0.25 exceeds the threshold.
Use `exam=false` for the earlier hazard-only screens.
"""
function screen_clips!(rollout, c::Curriculum; segment::Int=500, runup::Int=100,
                       exam::Bool=true, threshold=0.6)
    segment >= 0 && runup >= 0 && isfinite(threshold) && threshold >= 0 ||
        throw(ArgumentError("invalid screen segment, runup or threshold"))
    n = length(c.lengths)
    risk, body_peak, peak_frame = zeros(n), zeros(n), ones(Int, n)
    bin_peak = zeros(length(c.bins))
    for (i, len) in enumerate(c.lengths)
        width = iszero(segment) ? len : segment
        for start in 1:width:len
            lo, hi = max(1, start-runup), min(len, start+width-1)
            hi == lo && continue
            margins, errors = rollout(i, lo, hi)
            count = length(margins)
            (count == hi-lo || (0 < count < hi-lo && last(margins) > 1)) ||
                throw(DimensionMismatch("clip $i needs $(hi-lo) margins or a predicted fall"))
            errors === nothing || length(errors) == count ||
                throw(DimensionMismatch("need one body error per transition"))
            for j in 1:count
                f = lo + j
                m = margins[j]
                isfinite(m) && m >= 0 || throw(ArgumentError("invalid margin"))
                v = min(m, 1.0)
                if v > risk[i]
                    risk[i], peak_frame[i] = v, f
                end
                b = _bin(c, i, f)
                bin_peak[b] = max(bin_peak[b], v)
                if errors !== nothing && (j-1) % 4 == 0
                    e = errors[j]
                    isfinite(e) && e >= 0 || throw(ArgumentError("invalid body error"))
                    body_peak[i] = max(body_peak[i], e)
                end
                m > 1 && break
            end
        end
    end
    score = risk .+ body_peak ./ 0.25
    failed = score .> threshold
    learned = _screen_evidence!(c, bin_peak, failed, peak_frame, exam)
    (; risk, score, failed, peak_frame, bin_peak, body_peak, learned)
end

function screen_clips!(c::Curriculum, margins; body_errors=nothing, kwargs...)
    n = length(c.lengths)
    length(margins) == n && (body_errors === nothing || length(body_errors) == n) ||
        throw(DimensionMismatch("need one trace per clip"))
    screen_clips!(c; segment=0, kwargs...) do i, lo, hi
        (margins[i], body_errors === nothing ? nothing : body_errors[i])
    end
end

"""Pooled, squared per-bin hazards for run-up ranking and progress measurement."""
function segment_hazards(c::Curriculum)
    for b in eachindex(c.bins)
        _evidence!(c, b)
    end
    avg = sum(s -> s.deficit, c.bins) / max(1e-30, sum(s -> s.visits, c.bins))
    map(eachindex(c.bins)) do b
        s = c.bins[b]
        visits, failures, near, deficit = s.visits, s.failures, s.near, s.deficit
        if c.twin[b] != b
            t = c.bins[c.twin[b]]
            visits += t.visits
            failures += t.failures
            near += t.near
            deficit += t.deficit
        end
        excess = max(0, deficit - avg * visits)
        ((c.bin_frames * failures + near + 0.5 * excess) / (visits + c.bin_frames))^2
    end
end

"""Beta parameters of recent exam candidates and segments with at least 0.5 decayed real falls."""
function review_posterior(c::Curriculum)
    bins = Int[]
    falls, crossings = Float64[], Float64[]
    for b in eachindex(c.bins)
        s = _evidence!(c, b)
        c.flags[b] || s.falls >= 0.5 || continue
        push!(bins, b)
        push!(falls, s.falls)
        # Pass evidence only comes from episodes run from the first frame.
        push!(crossings, s.full_steps / c.bin_frames + max(s.falls - s.full_falls, 0))
    end
    prior = clamp(sum(falls) / max(sum(crossings), 1e-9), 1e-4, 1-1e-4)
    alpha = max.(falls .+ prior, 1e-3)
    beta = max.(max.(crossings .+ 1 .- falls, 0) .+ (1-prior), 1e-3)
    (; bins, falls, crossings, prior, alpha, beta)
end

# Marsaglia-Tsang log-Gamma sample. Compare log-odds instead of Beta draws
# directly to keep their ordering when the small-shape tails underflow.
function _loggamma_draw(rng, a)
    a < 1 && return _loggamma_draw(rng, a+1) - randexp(rng)/a
    d = a - 1/3
    k = inv(sqrt(9d))
    while true
        x = randn(rng)
        k*x <= -1 && continue
        t = 3log1p(k*x)
        -randexp(rng) < 0.5*x^2 + d*(t - expm1(t)) && return log(d) + t
    end
end

function _practice_cache!(rng, c)
    if c.cache_step < 0 || c.steps - c.cache_step >= 8
        p = review_posterior(c)
        k = min(c.review_capacity, length(p.bins))
        if k == length(p.bins)
            c.cache = p.bins
        else
            draw = [_loggamma_draw(rng, a) - _loggamma_draw(rng, b) for (a,b) in zip(p.alpha, p.beta)]
            c.cache = p.bins[partialsortperm(draw, 1:k; rev=true)]
        end
        c.cache_step = c.steps
    end
    if c.reverse_step < 0 || c.steps - c.reverse_step >= 50
        h = segment_hazards(c)
        k = min(512, length(h))
        if any(s -> s.falls >= 1, c.bins)
            boost = maximum(h) + 1
            for (b, s) in enumerate(c.bins)
                h[b] = s.falls >= 1 ? boost + s.falls : s.since_flag < 100 ? max(h[b], 1e-12) : 0
            end
            k = min(k, count(>(0), h))
        end
        # Retain up to half the previous set for unfinished bisections.
        keep = filter(c.runups) do b
            s = c.bins[b]
            (s.lo >= 0 || s.hi < 9) && s.hi - s.lo > 1
        end
        resize!(keep, min(length(keep), k ÷ 2))
        h[keep] .= -Inf
        c.runups = append!(keep, partialsortperm(h, 1:k-length(keep); rev=true))
        c.reverse_step = c.steps
    end
end

"""A sampled training episode. `target` is a global bin (0 if absent). `frame` and `deadline` are clip-local."""
mutable struct ResetPlan
    mode::Symbol
    clip::Int
    frame::Int
    target::Int
    lead::Int
    deadline::Int
    carried::Any
end

function _reset_frame(rng, c, b)
    f = _bin_start(c, b)
    rand(rng, f:min(f+c.bin_frames-1, c.lengths[c.clip[b]]-1))
end

"""
    sample_reset(rng, c)

Draw a type-balanced base start, a review start, or a reverse-bisection
run-up. When `plan.carried !== nothing`, restore this saved simulator state
(including the previous action), using the returned frame.
"""
function sample_reset(rng, c::Curriculum)
    b = isempty(c.groups) ? rand(rng, eachindex(c.bins)) : rand(rng, rand(rng, c.groups))
    f, mode, target, lead = _reset_frame(rng, c, b), :base, 0, 0
    if c.steps >= c.warmup
        _practice_cache!(rng, c)
        draw = rand(rng)
        if !isempty(c.cache) && draw < c.review_share
            mode = :review
            b = rand(rng, c.cache)
            b > c.first_bin[c.clip[b]] && rand(rng, Bool) && (b -= 1)
            if rand(rng, Bool)
                f = 1
            else
                f, target = _reset_frame(rng, c, b), b
            end
        elseif !isempty(c.cache) && draw < c.review_share + c.reverse_share
            mode = :reverse
            target = rand(rng, c.runups)
            s = c.bins[target]
            distance = s.hi - s.lo > 1 ? (s.lo + s.hi) ÷ 2 : s.hi
            lead = min(distance, 8, target - c.first_bin[c.clip[target]])
            b = target - lead
            f = _bin_start(c, b)
        end
    end
    i = c.clip[b]
    deadline = c.lengths[i]
    if mode == :review && target != 0
        deadline = min(deadline, _bin_start(c, target) + 2*c.bin_frames)
    end
    carried = nothing
    if f > 1
        row = c.carried[mod1(b, length(c.carried))]
        if row !== nothing && row.bin == b && row.frame <= f
            f, carried = row.frame, deepcopy(row.state)
        end
    end
    ResetPlan(mode, i, f, target, lead, deadline, carried)
end

function _advance_runup!(c, plan, f, fell)
    b = plan.target
    s = c.bins[b]
    passed = f >= min(_bin_start(c, b) + c.bin_frames, c.lengths[plan.clip])
    if passed
        s.lo = max(s.lo, plan.lead)
        if s.hi <= s.lo
            s.hi = plan.lead >= b - c.first_bin[plan.clip] ? s.lo + 1 : 9
        end
        plan.deadline = min(plan.deadline, f + c.bin_frames)
    elseif fell
        s.hi = min(s.hi, plan.lead)
        s.lo = min(s.lo, s.hi - 1)
    end
    (passed || fell) && (plan.target = 0)
end

"""
    observe_step!(c, plan, frame, margin; track=1, state=nothing)
    observe_step!(c, clip, frame, margin; track=1, from_start=true, state=nothing)

Record one physics transition from frame to frame+1 and return whether to
end the episode. `track` is the tracking component divided by maximum step
reward. `state` may contain any copyable post-step simulator state and action.
Only store a nonterminal crossing reached from the first frame or another
carried start. Each call advances the single-environment curriculum clock.
"""
function observe_step!(c::Curriculum, i::Integer, frame::Integer, margin::Real;
                       track=1.0, from_start=true, state=nothing, plan=nothing)
    1 <= frame < c.lengths[i] || throw(ArgumentError("expected a nonterminal starting frame"))
    isfinite(track) && isfinite(margin) && margin >= 0 || throw(ArgumentError("invalid evidence"))
    f = frame + 1
    fell = margin > 1
    b = _bin(c, i, f)
    c.steps += 1
    s = _evidence!(c, b)
    s.visits += 1
    s.deficit += clamp(1-track, 0, 1)
    s.full_steps += from_start
    s.full_falls += fell && from_start
    s.since_flag += 1
    if fell
        s.failures += 1
        s.falls += 1
        s.safe_steps = 0
        s.level_falls += 1
        s.level > 0 && (s.level = 1)
        if s.level_falls >= 2
            _join!(s)
            _join!(c.bins[c.twin[b]])
        end
    else
        s.near += clamp(2margin - 1, 0, 1)
        if s.level > 0
            s.safe_steps += 1
            if s.safe_steps >= c.bin_frames
                s.level = 2
                s.safe_steps -= c.bin_frames
            end
        end
        lineage = from_start || (plan !== nothing && plan.carried !== nothing)
        if lineage && state !== nothing && f < c.lengths[i] && b != _bin(c, i, frame)
            c.carried[mod1(b, length(c.carried))] = (bin=b, frame=f, state=deepcopy(state))
        end
    end
    if plan !== nothing
        plan.mode == :reverse && plan.target != 0 && _advance_runup!(c, plan, f, fell)
        return fell || f >= plan.deadline
    end
    fell || f == c.lengths[i]
end

function observe_step!(c::Curriculum, plan::ResetPlan, frame::Integer, margin::Real; kwargs...)
    plan.frame <= frame < plan.deadline || throw(ArgumentError("frame outside the sampled episode"))
    observe_step!(c, plan.clip, frame, margin; from_start=plan.frame == 1, plan, kwargs...)
end

"""
    reference_clusters(clips; bin_frames=50, clusters=1024, iterations=12, rng=Xoshiro(0))

Labels for type-balanced base resets from a vector of reference clips.
Run k-means on per-bin mean root and joint features. The nine standardized
root features get twice the weight of joint angles, as in reference_rarity.
"""
function reference_clusters(clips; bin_frames::Int=50, clusters::Int=1024,
                            iterations::Int=12, rng=Xoshiro(0))
    !isempty(clips) && all(clip -> length(clip) >= 2, clips) ||
        throw(ArgumentError("need at least two frames per clip"))
    min(bin_frames, clusters, iterations) > 0 || throw(ArgumentError("invalid clustering parameters"))
    n = sum(clip -> cld(length(clip)-1, bin_frames), clips)
    k = min(n, clusters)
    x = zeros(38, n)
    i = 0
    for clip in clips, f in 1:bin_frames:length(clip)-1
        i += 1
        last_frame = f + bin_frames >= length(clip) ? length(clip) : f + bin_frames - 1
        for j in f:last_frame
            s = clip[j]
            x[1,i] += s.p[3]
            @views x[2:4,i] .+= s.R[3,:]
            x[5,i] += hypot(s.v[1], s.v[2])
            x[6,i] += s.v[3]
            @views x[7:9,i] .+= s.R' * s.w
            @views x[10:38,i] .+= s.q
        end
        @views x[:,i] ./= last_frame - f + 1
    end
    all(isfinite, x) || throw(ArgumentError("nonfinite reference features"))
    n == 1 && return [1]
    x .= (x .- mean(x; dims=2)) ./ max.(std(x; dims=2), 1e-6)
    x[1:9,:] .*= 2
    centers = x[:,randperm(rng, n)[1:k]]
    labels, counts = zeros(Int, n), zeros(Int, k)
    for _ in 1:iterations
        for (j, point) in enumerate(eachcol(x))
            best = Inf
            for (l, center) in enumerate(eachcol(centers))
                d = 0.0
                @simd for r in eachindex(point)
                    d += abs2(point[r] - center[r])
                end
                if d < best
                    best, labels[j] = d, l
                end
            end
        end
        fill!(centers, 0)
        fill!(counts, 0)
        for (j, l) in enumerate(labels)
            @views centers[:,l] .+= x[:,j]
            counts[l] += 1
        end
        for (l, center) in enumerate(eachcol(centers))
            if counts[l] == 0
                @views center .= x[:,rand(rng, 1:n)]
            else
                center ./= counts[l]
            end
        end
    end
    labels
end
