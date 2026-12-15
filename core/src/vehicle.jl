module VehicleHelpers

export bicycle_velocity, bicycle_step, bicycle_step_jacobian, bicycle_rollout
export ellipse_value, ellipse_gradient

_valid_scalar(x) = x isa Real && !(x isa Bool) && isfinite(x)

function _check_bicycle(ref, L, lr)
    ref isa Symbol && ref in (:rear, :cg, :front) ||
        throw(ArgumentError("ref must be :rear, :cg, or :front"))
    _valid_scalar(L) && L > 0 || throw(ArgumentError("L must be finite and positive"))
    _valid_scalar(lr) && 0 <= lr < L || throw(ArgumentError("lr must satisfy 0 ≤ lr < L"))
end

# Keep ordinary inputs in native arithmetic. If the product overflows or
# underflows before division, separate its exponent first.
function _scaled_product(distance, gain, L)
    p = distance * gain
    if p isa Union{Float16,Float32,Float64} && (!isfinite(p) || abs(p) < floatmin(typeof(p))) &&
            !iszero(distance) && !iszero(gain)
        d, i = frexp(float(distance))
        g, j = frexp(float(gain))
        l, k = frexp(float(L))
        return ldexp(d * g / l, i + j - k)
    end
    return p / L
end

# Unit travel direction and change of body heading for signed travel d.
function _bicycle_motion(θ, δ, d, ref, L, lr)
    s, c = sincos(θ)
    if ref === :rear
        gain = tan(δ)
        return c, s, _scaled_product(d, gain, L), gain, one(c)
    elseif ref === :front
        sb, cb = sincos(δ)
        gain = sb
    else
        slope = tan(δ)
        tb = _scaled_product(lr, slope, L)
        cb = inv(hypot(one(tb), tb))
        sb = tb * cb
        gain = slope * cb
    end
    # Rotate separately to retain the steering offset even for large θ.
    return c * cb - s * sb, s * cb + c * sb, _scaled_product(d, gain, L), gain, cb
end

"""
    bicycle_velocity(θ, δ, v; ref=:rear, L=2.7, lr=1.5)

Return `(ẋ, ẏ, θ̇)` for a kinematic bicycle. `δ` is the front wheel
steering angle in radians, `L` is the wheelbase, and `lr` is the distance
from the rear axle to the centre of gravity. `ref` selects `:rear`, `:cg`,
or `:front` as the point whose position and speed are represented.
"""
function bicycle_velocity(θ, δ, v; ref=:rear, L=2.7, lr=1.5)
    _check_bicycle(ref, L, lr)
    all(_valid_scalar, (θ, δ, v)) || throw(ArgumentError("state values must be finite reals"))
    c, s, ω, _, _ = _bicycle_motion(θ, δ, v, ref, L, lr)
    return v * c, v * s, ω
end

function _triple(values)
    values isa Union{Tuple,AbstractVector} ||
        throw(ArgumentError("expected a tuple or vector"))
    length(values) == 3 || throw(DimensionMismatch("expected three values"))
    x, y, z = values
    return x, y, z
end

function _pose_type(state, ref, L, lr)
    _check_bicycle(ref, L, lr)
    x, y, θ = _triple(state)
    all(_valid_scalar, (x, y, θ)) || throw(ArgumentError("pose must contain finite reals"))
    return promote_type(typeof(x), typeof(y), typeof(θ), typeof(L), typeof(lr))
end

function _control_type(T, δ, v, dt)
    all(_valid_scalar, (δ, v, dt)) && dt >= 0 ||
        throw(ArgumentError("controls must be finite reals with dt ≥ 0"))
    return promote_type(T, typeof(δ), typeof(v), typeof(dt))
end

function _initial_pose(T, state, ref, L, lr)
    pose = T.(_triple(state))
    all(isfinite, pose) || throw(ArgumentError("pose overflows the working precision"))
    _check_bicycle(ref, T(L), T(lr))
    return pose
end

function _step_inputs(state, δ, v, dt, ref, L, lr)
    T = float(_control_type(_pose_type(state, ref, L, lr), δ, v, dt))
    pose = _initial_pose(T, state, ref, L, lr)
    return pose, T(δ), T(v), T(dt), ref, T(L), T(lr)
end

function _bicycle_arc((x, y, θ), δ, v, dt, ref, L, lr)
    d = v * dt
    isfinite(δ) && isfinite(d) || throw(ArgumentError("steering or travel distance overflows"))
    if iszero(d)
        iszero(v) || iszero(dt) || throw(ArgumentError("travel distance underflows"))
    end
    c, s, turn, gain, cb = _bicycle_motion(θ, δ, d, ref, L, lr)
    isfinite(turn) || throw(ArgumentError("heading change overflows"))

    # Integrate the circular arc in the midpoint direction. sin(h)/h tends
    # to one, so straight motion needs no radius or steering tolerance.
    h = turn / 2
    sh, ch = sincos(h)
    chord = iszero(h) ? d : _scaled_product(d, sh, h)
    cm, sm = c * ch - s * sh, s * ch + c * sh
    dx, dy = chord * cm, chord * sm
    next = iszero(d) ? (x, y, θ) : (x + dx, y + dy, θ + turn)
    all(isfinite, next) || throw(ArgumentError("resulting pose overflows"))
    return (; next, d, dx, dy, h, sh, ch, cm, sm, gain, cb)
end

"""
    bicycle_step(state, δ, v, dt; ref=:rear, L=2.7, lr=1.5)

Advance an `(x, y, θ)` tuple or vector by duration `dt ≥ 0` with constant
steering `δ` and signed speed `v` at the selected reference point. Return
an `(x, y, θ)` tuple with unwrapped heading in radians. See
[`bicycle_velocity`](@ref) for the reference points and vehicle dimensions.

The circular arc is integrated analytically. All inputs must be finite,
non-Boolean reals, with representable signed distance, turn and final pose.
"""
function bicycle_step(state, δ, v, dt; ref=:rear, L=2.7, lr=1.5)
    return _bicycle_arc(_step_inputs(state, δ, v, dt, ref, L, lr)...).next
end

# Derivative of sin(h)/h. Near zero the two terms in the quotient cancel.
# Use the alternating series -h/3 + h³/30 - h⁵/840 + ... to working precision.
function _sinc_derivative(h, sh, ch)
    abs(h) > 0.5 && return (ch - sh / h) / h
    term = total = -h / 3
    k = 1
    while true
        term *= -h * h / (2k * (2k + 3))
        updated = total + term
        updated == total && return total
        total = updated
        k += 1
    end
end

"""
    bicycle_step_jacobian(state, δ, v, dt; ref=:rear, L=2.7, lr=1.5)

Return `(; next, A, B)` for one [`bicycle_step`](@ref), with the same pose
tuple `next` and two analytic 3×3 Jacobians. Rows are ordered as `(x, y, θ)`.
Columns of `A` are the initial pose coordinates. Columns of `B` are steering
angle, signed speed and duration `(δ, v, dt)`. For a fixed time step, use
`B[:, 1:2]`. At `dt = 0` the last column is the right derivative.

The speed and pose must use the same reference point. Dimensions are fixed
during differentiation. Non-finite derivatives raise `ArgumentError`.
"""
function bicycle_step_jacobian(state, δ, v, dt; ref=:rear, L=2.7, lr=1.5)
    pose, δ, v, dt, ref, L, lr = _step_inputs(state, δ, v, dt, ref, L, lr)
    (; next, d, dx, dy, h, sh, ch, cm, sm, gain, cb) =
        _bicycle_arc(pose, δ, v, dt, ref, L, lr)

    # β is the travel direction relative to the body, gain = L * curvature.
    # For the rear and CG references, gain = cos(β) * tan(δ), so the
    # common factor cos(β)^2 * sec(δ)^2 can be evaluated without subtraction.
    if ref === :front
        βδ, gainδ = one(d), cb
    else
        # Near ±π/2 a finite Float16 tangent can overflow when squared,
        # even though the final derivative for a short step is finite.
        factor = cb * cb + (gain isa Float16 ? Float32(gain)^2 : gain * gain)
        βδ = ref === :rear ? zero(d) : _scaled_product(lr, factor, L)
        gainδ = cb * factor
    end
    turnδ = _scaled_product(d, gainδ, L)
    hδ = turnδ / 2
    chordδ = d * _sinc_derivative(h, sh, ch) * hδ
    dxδ = chordδ * cm - (βδ + hδ) * dy
    dyδ = chordδ * sm + (βδ + hδ) * dx

    # Varying distance moves the endpoint along its final unit tangent.
    ce, se = cm * ch - sm * sh, sm * ch + cm * sh
    A = [one(d)  zero(d) -dy
         zero(d) one(d)   dx
         zero(d) zero(d)  one(d)]
    T = typeof(d)
    B = T[dxδ   dt*ce   v*ce
          dyδ   dt*se   v*se
          turnδ _scaled_product(dt, gain, L) _scaled_product(v, gain, L)]
    all(isfinite, B) || throw(ArgumentError("bicycle step Jacobian overflows"))
    return (; next, A, B)
end

"""
    bicycle_rollout(initial, controls; ref=:rear, L=2.7, lr=1.5)

Apply [`bicycle_step`](@ref) for each `(δ, v, dt)` triple in a vector or
tuple of controls. The returned vector contains the initial pose and one
pose per command, including zero-duration commands. The floating-point
type is promoted across the initial pose, vehicle dimensions and all
controls before integration. Inputs are unchanged.
"""
function bicycle_rollout(initial, controls; ref=:rear, L=2.7, lr=1.5)
    controls isa Union{Tuple,AbstractVector} ||
        throw(ArgumentError("controls must be a vector or tuple of triples"))
    S = _pose_type(initial, ref, L, lr)
    for control in controls
        S = _control_type(S, _triple(control)...)
    end
    T = float(S)
    pose = _initial_pose(T, initial, ref, L, lr)
    path = Vector{NTuple{3,T}}(undef, length(controls) + 1)
    path[1] = pose
    L, lr = T(L), T(lr)
    for (i, control) in enumerate(controls)
        δ, v, dt = T.(_triple(control))
        pose = _bicycle_arc(pose, δ, v, dt, ref, L, lr).next
        path[i + 1] = pose
    end
    return path
end

coordinate_difference(x, y) = float(x - y)

function coordinate_difference(x::Integer, y::Integer)
    T = promote_type(typeof(float(x)), typeof(float(y)))
    difference = try
        Base.Checked.checked_sub(x, y)
    catch error
        error isa Union{OverflowError,InexactError} || rethrow()
        # The common path stays machine-sized; only overflowing or incompatible
        # signed/unsigned inputs need a wider intermediate.
        big(x) - big(y)
    end
    return T(difference)
end

function ellipse_coordinates(x, y, xc, yc, a, b, ψ)
    isfinite(a) && a > 0 || throw(ArgumentError("ellipse semiaxis a must be finite and positive"))
    isfinite(b) && b > 0 || throw(ArgumentError("ellipse semiaxis b must be finite and positive"))
    all(isfinite, (x, y, xc, yc, ψ)) ||
        throw(ArgumentError("ellipse coordinates and angle must be finite"))
    sn, cn = sincos(ψ)
    # Subtract integers exactly before conversion so nearby large coordinates
    # retain their separation as well as avoiding machine-integer wraparound.
    Δx, Δy = coordinate_difference(x, xc), coordinate_difference(y, yc)
    return cn * Δx + sn * Δy, -sn * Δx + cn * Δy, sn, cn
end

"""
    ellipse_value(x, y, xc, yc, a, b, ψ)

The obstacle residual `1 - (x′/a)^2 - (y′/b)^2` in an ellipse's rotated
coordinate frame. Positive values are inside the ellipse; `ψ` is in radians.
"""
function ellipse_value(x, y, xc, yc, a, b, ψ)
    x′, y′, _, _ = ellipse_coordinates(x, y, xc, yc, a, b, ψ)
    return 1 - (x′ / a)^2 - (y′ / b)^2
end

"""Return the analytic `(∂c/∂x, ∂c/∂y)` of [`ellipse_value`](@ref)."""
function ellipse_gradient(x, y, xc, yc, a, b, ψ)
    x′, y′, sn, cn = ellipse_coordinates(x, y, xc, yc, a, b, ψ)
    # Squaring a valid semiaxis can overflow/underflow even when its gradient
    # is representable; divide in stages to preserve that range.
    u, w = ellipse_axis_gradient(x′, a), ellipse_axis_gradient(y′, b)
    return u * cn - w * sn, u * sn + w * cn
end

function ellipse_axis_gradient(coordinate, semiaxis)
    scaled = coordinate / semiaxis
    doubled = -2 * scaled
    # Multiply first to retain subnormal results, but divide first if the
    # factor of two would overflow before a large semiaxis reduces it again.
    return isfinite(doubled) ? doubled / semiaxis : -2 * (scaled / semiaxis)
end

end # module VehicleHelpers
