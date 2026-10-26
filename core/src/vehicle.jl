module VehicleHelpers

export bicycle_velocity, ellipse_value, ellipse_gradient

"""
    bicycle_velocity(θ, δ, v; ref=:rear, L=2.7, lr=1.5)

Return `(ẋ, ẏ, θ̇)` for a kinematic bicycle. `δ` is the front wheel
steering angle in radians, `L` is the wheelbase, and `lr` is the distance
from the rear axle to the centre of gravity. `ref` selects `:rear`, `:cg`,
or `:front` as the point whose position and speed are represented.
"""
function bicycle_velocity(θ, δ, v; ref=:rear, L=2.7, lr=1.5)
    ref in (:rear, :cg, :front) || throw(ArgumentError("ref must be :rear, :cg, or :front"))
    isfinite(L) && L > 0 || throw(ArgumentError("L must be finite and positive"))
    isfinite(lr) && 0 <= lr < L || throw(ArgumentError("lr must satisfy 0 ≤ lr < L"))
    all(isfinite, (θ, δ, v)) || throw(ArgumentError("state values must be finite"))
    if ref === :cg
        β = atan(lr * tan(δ), L)
        s, c = sincos(θ + β)
        ω = v * cos(β) * tan(δ) / L
    elseif ref === :front
        s, c = sincos(θ + δ)
        ω = v * sin(δ) / L
    else
        s, c = sincos(θ)
        ω = v * tan(δ) / L
    end
    return v * c, v * s, ω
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
