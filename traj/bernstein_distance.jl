# A relative trajectory is cubic on every common jerk interval. Work in
# exact rationals of the given binary coordinates through polynomial
# construction. Subdivision then needs only integers and powers of two.
const _DistanceQ = Rational{BigInt}
const _DegreeSix = NTuple{7,BigInt}

# Build the squared-distance polynomial in the degree-six Bernstein
# basis, and advance the relative kinematic state to the end of the span.
function _distance_controls!(p,v,a,j,h)
    Q = _DistanceQ
    b = zeros(Q,7)
    for i in eachindex(p)
        vh, ah, jh = v[i]*h, a[i]*h, j[i]*h
        endp = p[i] + vh + ah*h/2 + jh*h*h/6
        # 3rd-degree control points multiplied by their binomial factors.
        z = (p[i],3p[i]+vh,3p[i]+2vh+ah*h/2,endp)
        for l in 1:4, r in l:4
            b[l+r-1] += (l==r ? 1 : 2)*z[l]*z[r]
        end
        p[i],v[i],a[i] = endp,v[i]+ah+jh*h/2,a[i]+jh
    end
    for i in 1:7
        b[i] /= binomial(6,i-1)
    end
    scale = mapreduce(denominator,lcm,b)
    coefficients = ntuple(i->numerator(b[i])*div(scale,denominator(b[i])),7)
    return coefficients,scale
end

# de Casteljau at one half. The two children share denominator 64*scale.
function _bisect_distance(b::_DegreeSix)
    work = collect(b)
    left,right = similar(work),similar(work)
    @inbounds for n in 7:-1:1
        left[8-n] = work[1] << (n-1)
        right[n] = work[n] << (n-1)
        for i in 1:n-1
            work[i] += work[i+1]
        end
    end
    return (Tuple(left)::_DegreeSix,Tuple(right)::_DegreeSix)
end

# The minimum control value bounds the curve from below. Actual
# evaluations at the two ends bound its minimum from above. Return
# both numerators at the same final scale, plus the best dyadic index.
function _minimum_distance_box(b::_DegreeSix, depth::Int)
    low = max(zero(BigInt),minimum(b))
    high = min(first(b),last(b))
    if depth==0 || low==high
        index = first(b)<=last(b) ? zero(BigInt) : one(BigInt)<<depth
        return low<<(6depth),high<<(6depth),index
    end
    left,right = _bisect_distance(b)
    l1,u1,i1 = _minimum_distance_box(left,depth-1)
    l2,u2,i2 = _minimum_distance_box(right,depth-1)
    return min(l1,l2),min(u1,u2),u1<=u2 ? i1 : (one(BigInt)<<(depth-1))+i2
end

function _trim_degree!(p)
    while !isempty(p) && iszero(last(p))
        pop!(p)
    end
    return p
end

# A ball tangent at a non-dyadic time can have every sampled endpoint
# outside it. Count roots in the unresolved interval by Sturm's theorem.
# The caller has already checked that both endpoints are strictly positive.
function _distance_has_root(b::_DegreeSix)
    Q = _DistanceQ
    work = collect(b)
    p = Q[]
    # Coefficient of u^k = binomial(6,k) times the kth forward difference.
    for k in 0:6
        push!(p,binomial(6,k)*work[1])
        for i in 1:6-k
            work[i] = work[i+1]-work[i]
        end
    end
    _trim_degree!(p)
    q = Q[(i-1)*p[i] for i in 2:length(p)]
    v0 = v1 = 0
    prev0 = prev1 = 0
    while !isempty(p)
        s0,s1 = sign(first(p)),sign(sum(p))
        if !iszero(s0)
            v0 += !iszero(prev0) && prev0 != s0
            prev0 = s0
        end
        if !iszero(s1)
            v1 += !iszero(prev1) && prev1 != s1
            prev1 = s1
        end
        isempty(q) && break
        while length(p)>=length(q)
            d = length(p)-length(q)
            c = last(p)/last(q)
            for i in eachindex(q)
                p[i+d] -= c*q[i]
            end
            _trim_degree!(p)
        end
        p,q = q,-p
    end
    return v0>v1
end

# Find the earliest closed-ball contact. A nonnegative control polygon
# with positive first value cannot have a zero in the open interval.
function _first_nonpositive(b::_DegreeSix,depth::Int)
    first(b)<=0 && return (zero(BigInt),zero(BigInt))
    if minimum(b)>=0
        finish = one(BigInt)<<depth
        return iszero(last(b)) ? (finish,finish) : nothing
    end
    if depth==0
        last(b)<=0 || _distance_has_root(b) || return nothing
        return (zero(BigInt),one(BigInt))
    end
    left,right = _bisect_distance(b)
    first_half = _first_nonpositive(left,depth-1)
    first_half !== nothing && return first_half
    second_half = _first_nonpositive(right,depth-1)
    second_half === nothing && return nothing
    shift = one(BigInt)<<(depth-1)
    return (shift+second_half[1],shift+second_half[2])
end

# Outward rounding of sqrt(n/d) to binary64, including subnormals.
# Avoid forming n/d as a floating-point number, which can overflow or
# underflow even for distances representable as ordinary Float64 values.
function _distance_round(x::_DistanceQ,up::Bool)
    iszero(x) && return 0.
    n,d = numerator(x),denominator(x)
    e = fld(ndigits(n;base=2)-ndigits(d;base=2),2)
    (n << max(0,-2e)) < (d << max(0,2e)) && (e-=1)
    e > 1023 && return up ? Inf : floatmax(Float64)
    step = max(e-52,-1074)
    a,b = n << max(0,-2step),d << max(0,2step)
    units = isqrt(div(a,b))
    lower = ldexp(Float64(units),step)
    return up && units^2*b != a ? nextfloat(lower) : lower
end

@inline function _distance_level(b,scale,r2)
    level = numerator(r2)*scale
    return ntuple(i -> b[i]*denominator(r2)-level,7)
end

function _attains_level(b,scale,r2)
    shifted = _distance_level(b,scale,r2)
    min(first(shifted),last(shifted))<=0 && return true
    return minimum(shifted)<0 && _distance_has_root(shifted)
end

# A coarse subdivision can leave a wide interval, especially near a
# repeated root. Exact level queries let us bisect over the ordered
# bit patterns of nonnegative Float64 values without a spatial tolerance.
function _tight_distance_bounds(b,scale,lower,upper)
    lower == upper && return lower,upper
    left = _distance_round(lower,false)
    right = _distance_round(upper,true)
    if _DistanceQ(left)^2 == lower && _attains_level(b,scale,lower)
        return lower,lower
    end
    lo,hi = reinterpret(UInt64,left),reinterpret(UInt64,right)
    while hi-lo>1
        mid = lo+((hi-lo)>>1)
        level = _DistanceQ(reinterpret(Float64,mid))^2
        if _attains_level(b,scale,level)
            upper,hi = level,mid
        else
            lower,lo = level,mid
        end
    end
    return lower,upper
end
