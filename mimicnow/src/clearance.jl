# CPU port of MimicNow's self_collision.py and start_state.py. These fitted G1
# signed distances guide *imagined* trajectories. Physics still resolves contacts.
export ClearanceModel, load_clearance, leg_gap, separate_legs!, clearance_cost

struct _GapNet
    lo::Vector{Float32}
    span::Vector{Float32}
    weights::NTuple{4,Matrix{Float32}}
    biases::NTuple{4,Vector{Float32}}
end

struct ClearanceModel
    leg::_GapNet
    body::_GapNet
    leg_hi::Vector{Float32}
end

_gap_sigmoid(x) = 1f0 / (1f0 + exp(-x))
_gap_silu(x) = x * _gap_sigmoid(x)

function _gap_forward(net::_GapNet, q)
    x = (q .- net.lo) ./ net.span .* 2f0 .- 1f0
    s, c = sin.(q), cos.(q)
    w, b = net.weights, net.biases
    z1 = w[1] * vcat(x, s, c) .+ b[1]
    z2 = w[2] * _gap_silu.(z1) .+ b[2]
    z3 = w[3] * _gap_silu.(z2) .+ b[3]
    gaps = 0.05f0 .* (w[4] * _gap_silu.(z3) .+ b[4])
    gaps, (; s, c, z=(z1, z2, z3))
end

# d(sum(gaps .* adjoint))/dq through the frozen network.
function _gap_pullback(net::_GapNet, tape, adjoint)
    d = net.weights[4]' * adjoint
    for i in 3:-1:1
        z = tape.z[i]
        for k in eachindex(z)
            σ = _gap_sigmoid(z[k])
            d[k] *= σ * (1f0 + z[k] * (1f0 - σ))
        end
        d = net.weights[i]' * d
    end
    n = length(net.lo)
    @views 0.05f0 .* (d[1:n] .* 2f0 ./ net.span .+ d[n+1:2n] .* tape.c .-
                       d[2n+1:3n] .* tape.s)
end

function _clearance_pose(q::AbstractVector)
    length(q) == 29 || throw(DimensionMismatch("expected 29 G1 joint angles in SDK order"))
    x = Float32.(q)
    all(isfinite, x) || throw(ArgumentError("non-finite joint angle"))
    x
end

"""Predicted minimum left-to-right leg gap in metres for 29 G1 joint angles."""
leg_gap(model::ClearanceModel, q) = only(first(_gap_forward(model.leg, _clearance_pose(q)[1:12])))

"""
    separate_legs!(model, q; gap=0.01, steps=12) -> Bool

At a reference reset, project the first 12 joints of a simulator pose using the
fitted leg-distance gradient. Return whether the initial gap was below threshold.
The projection is bounded by the joint limits and may not reach the target.
Pass a copy of the pose to leave the reference unchanged.
"""
function separate_legs!(model::ClearanceModel, q::AbstractVector{<:AbstractFloat};
                        gap=0.01, steps::Integer=12)
    isfinite(gap) && gap >= 0 || throw(ArgumentError("invalid start gap"))
    steps > 0 || throw(ArgumentError("steps must be positive"))
    x = _clearance_pose(q)[1:12]
    for i in 1:steps
        g, tape = _gap_forward(model.leg, x)
        i == 1 && only(g) >= Float32(gap) && return false
        need = max(0f0, Float32(gap + 0.002) - only(g))
        dg = _gap_pullback(model.leg, tape, Float32[1])
        step = need / max(sum(abs2, dg), 1f-6)
        x .= clamp.(x .+ step .* dg, model.leg.lo, model.leg_hi)
        iszero(need) && break
    end
    q[1:12] .= x
    true
end

"""
    clearance_cost(model, q, qref=q; ...)

MimicNow's actor-only penalty and analytic derivative with respect to the
imagined joint angles `q`. The reference is held constant. Defaults match
configs/mimicnow.yaml, including the 0.1 maximum single-step tracking reward.
The critic and reported tracking return should exclude this penalty.
"""
function clearance_cost(model::ClearanceModel, q, qref=q;
                        leg_margin=0.05, leg_weight=1.0, body_margin=0.01,
                        body_weight=0.1, body_floor=0.01)
    lm, lw, bm, bw, floor = Float32.((leg_margin, leg_weight, body_margin, body_weight, body_floor))
    all(isfinite, (lm, lw, bm, bw, floor)) && lm > 0 && bm > 0 &&
        0 <= floor <= bm && lw >= 0 && bw >= 0 || throw(ArgumentError("invalid clearance settings"))
    x = _clearance_pose(q)
    ref = qref === q ? x : _clearance_pose(qref)
    g, leg_tape = _gap_forward(model.leg, x[1:12])
    gap = only(g)
    dl = (lm - gap) / lm
    leg = (0.1f0 * lw) * clamp(dl, 0f0, 3f0)

    gaps, body_tape = _gap_forward(model.body, x)
    # With the paper defaults the lower and upper clamps coincide.
    target = if floor == bm
        floor
    else
        gref = ref === x ? gaps : first(_gap_forward(model.body, ref))
        clamp.(gref, floor, bm)
    end
    db = (target .- gaps) ./ bm
    total = sum(v -> max(v, 0f0), db)
    body = (0.1f0 * bw) * min(total, 3f0)

    # torch.clamp propagates the derivative at both endpoints.
    gradient = zeros(Float32, 29)
    if total <= 3f0 && any(>=(0f0), db)
        d = ifelse.(db .>= 0f0, -(0.1f0 * bw) / bm, 0f0)
        gradient .= _gap_pullback(model.body, body_tape, d)
    end
    if 0f0 <= dl <= 3f0
        gradient[1:12] .+= _gap_pullback(model.leg, leg_tape, Float32[-(0.1f0 * lw) / lm])
    end
    (; cost=leg + body, gradient, leg, body, gap)
end

const _LEG_SHA256 = "84d78c5c14b053a59f7680de97bd5c6fe6f0e476216e9f218cd659ec96287a9e"
const _BODY_SHA256 = "5280aa93a64006b521818bf51ebdcd4b1864945537d0d88f99e647d936cf9b42"
# One-based indices in this exact body checkpoint. prepare_clearance.py derives
# these from pair_names (33 left/right leg pairs) and structural (4 fixed gaps).
const _BODY_KEEP = setdiff(1:324, [5:8; 22:26; 40:45; 64:69; 87:92; 102:107; 269; 279; 322; 324])

function _gap_pt(path, digest, dims, first_weight)
    _, tensors = _pt_storages(path, [digest])
    weights = ntuple(i -> permutedims(reshape(tensors[first_weight + 2i - 2],
                                            dims[i], dims[i+1])), 4)
    biases = ntuple(i -> tensors[first_weight + 2i - 1], 4)
    if digest == _BODY_SHA256
        weights = Base.setindex(weights, weights[4][_BODY_KEEP, :], 4)
        biases = Base.setindex(biases, biases[4][_BODY_KEEP], 4)
    end
    _GapNet(tensors[1], tensors[2], weights, biases)
end

function _gap_npz(arrays, name, dims)
    weights = ntuple(i -> arrays["$(name)_weight$(i-1)"], 4)
    biases = ntuple(i -> arrays["$(name)_bias$(i-1)"], 4)
    net = _GapNet(arrays["$(name)_lo"], arrays["$(name)_span"], weights, biases)
    length(net.lo) == length(net.span) == dims[1] ÷ 3 && all(>(0), net.span) &&
        all(isfinite, net.lo) && all(isfinite, net.span) || error("invalid $name normalization")
    for (i, (w, b)) in enumerate(zip(net.weights, net.biases))
        size(w) == (dims[i+1], dims[i]) && length(b) == dims[i+1] &&
            all(isfinite, w) && all(isfinite, b) || error("invalid $name layer $i")
    end
    net
end

"""
    load_clearance(path) -> ClearanceModel

Read both SHA-256-pinned fitted networks from MimicNow's `data/g1_description`
directory, or the NPZ generated by `scripts/prepare_clearance.py`.
"""
function load_clearance(path::AbstractString)
    leg_dims = (36, 384, 384, 384, 1)
    if isdir(path)
        leg = _gap_pt(joinpath(path, "leg_gap_net.pt"), _LEG_SHA256, leg_dims, 3)
        # Storage 3 holds an unused int64 pair table, before the first weight.
        body = _gap_pt(joinpath(path, "body_gap_net.pt"), _BODY_SHA256,
                       (87, 512, 512, 512, 324), 4)
        # Exact upper limits in g1_29dof.xml, before span rounding.
        hi = Float32[2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
                     2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618]
    else
        arrays = NPZ.npzread(path)
        leg = _gap_npz(arrays, "leg", leg_dims)
        body = _gap_npz(arrays, "body", (87, 512, 512, 512, 287))
        hi = arrays["leg_hi"]
        size(hi) == (12,) && all(isfinite, hi) && all(hi .> leg.lo) ||
            error("invalid leg upper limits")
    end
    ClearanceModel(leg, body, hi)
end
