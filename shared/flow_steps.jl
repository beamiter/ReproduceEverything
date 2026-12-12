# Flow matching treats the last axis as the batch. Julia aligns lower-rank
# arrays on the first axis, so an unshaped length-B vector would otherwise
# modify features or even expand a singleton feature dimension.
function _flow_time_grid(times, shape; dense=false, mismatch=DimensionMismatch)
    n = length(shape)
    n > 0 && last(shape) > 0 || throw(ArgumentError("flow requires a batch axis"))
    times isa AbstractArray{<:Real} && ndims(times) > 0 &&
        size(times,ndims(times)) == last(shape) ||
        throw(mismatch("last time dimension must match the flow batch"))
    if length(times) == last(shape)
        dims = ntuple(i -> i==n ? last(shape) : 1, n)
        return size(times) == dims ? times : reshape(times,dims)
    end
    if dense && ndims(times)==n && all(i -> size(times,i) in (1,shape[i]),1:n)
        return times
    end
    throw(mismatch("incompatible flow time axes"))
end

# A field may return the same scratch array on successive calls. Snapshot
# each slope that will still be needed after another evaluation.
function _field_slope(field, x, t, keep)
    v = field(x,t)
    (v isa AbstractArray || v isa Number) && size(v) == size(x) ||
        throw(DimensionMismatch("field output must match state shape"))
    return keep ? copy(v) : v
end

# Preserve the usual expression when it is finite. Scale by the largest
# slope for the rare case where the sum overflows before averaging.
@inline function _heun_increment(dt, a, b)
    dt, a, b = promote(dt, a, b)
    s = a + b
    isfinite(s) && return (dt/2) * s
    return dt * (a/2 + b/2)
end

@inline function _rk4_increment(dt, a, b, c, d)
    dt, a, b, c, d = promote(dt, a, b, c, d)
    s = a + 2b + 2c + d
    isfinite(s) && return (dt/6) * s
    scale = max(abs(a), abs(b), abs(c), abs(d))
    return (dt * scale) * ((a/scale + 2*(b/scale) + 2*(c/scale) + d/scale)/6)
end

function _integrate_fixed_flow(field, x0, K, method)
    K = Int(K)
    K < 1 && throw(ArgumentError("K must be positive"))
    method in (:euler, :heun, :midpoint, :rk4) ||
        throw(ArgumentError("method must be :euler, :heun, :midpoint, or :rk4"))
    x = eltype(x0) === Float16 ? Float32.(x0) : copy(x0)
    T = float(eltype(x))
    dt = one(T) / K
    half = dt/2
    for k in 0:(K - 1)
        t0 = T(k) / K
        k1 = _field_slope(field, x, t0, method === :heun || method === :rk4)
        if method === :euler
            x = x .+ dt .* k1
        elseif method === :midpoint
            k2 = _field_slope(field, x .+ half .* k1, t0 + half, false)
            x = x .+ dt .* k2
        elseif method === :heun
            k2 = _field_slope(field, x .+ dt .* k1, T(k+1)/K, false)
            x = x .+ _heun_increment.(dt, k1, k2)
        else
            k2 = _field_slope(field, x .+ half .* k1, t0 + half, true)
            k3 = _field_slope(field, x .+ half .* k2, t0 + half, true)
            k4 = _field_slope(field, x .+ dt .* k3, T(k+1)/K, false)
            x = x .+ _rk4_increment.(dt, k1, k2, k3, k4)
        end
    end
    return x
end
