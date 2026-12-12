# Use the stored atom values, not a repeated addition of the first gap.
# A zero-reward, unit-discount backup is then an exact identity even for
# rounded Float32 grids. Scaling prevents overflow in wide intervals.
function _c51_deposit!(projected, column, scaled, exponent, location, mass)
    x = ldexp(location,-exponent)
    hi = searchsortedfirst(scaled,x)
    if hi <= 1
        projected[1,column] += mass
    elseif hi > length(scaled)
        projected[end,column] += mass
    elseif scaled[hi]==x
        projected[hi,column] += mass
    else
        lo = hi-1
        fraction = (x-scaled[lo])/(scaled[hi]-scaled[lo])
        projected[lo,column] += mass*(1-fraction)
        projected[hi,column] += mass*fraction
    end
end

# Project a distribution for each active column. The two public APIs
# supply either per-sample discounts or powers of a shared discount.
function _project_distribution(next_probabilities, rewards, terminated, support, discounts)
    n_atoms,batch_size = size(next_probabilities)
    n_atoms >= 2 || throw(ArgumentError("C51 requires at least two atoms"))
    length(support)==n_atoms || throw(DimensionMismatch("support must match atom count"))
    length(rewards)==length(terminated)==length(discounts)==batch_size ||
        throw(DimensionMismatch("C51 batch inputs must have equal lengths"))
    all(x->x isa Real && (x==0 || x==1),terminated) ||
        throw(ArgumentError("termination flags must be Bool or 0/1"))
    raw_support = vec(collect(support))
    support_values = Float64.(raw_support)
    all(isfinite,support_values) || throw(ArgumentError("support must remain finite in Float64"))
    all(diff(support_values) .> 0) || throw(ArgumentError("support must be strictly increasing"))
    _, exponent = frexp(maximum(abs,support_values))
    scaled = ldexp.(support_values,-exponent)
    delta = (last(scaled)-first(scaled))/(n_atoms-1)
    for i in 2:n_atoms-1
        # A representable sample may be half an ulp to either side of
        # the ideal interpolation of the endpoints.
        atom = raw_support[i]
        rounding = atom isa AbstractFloat ? ldexp(Float64(eps(atom)),-exponent)/2 : 0.
        expected = muladd(i-1,delta,first(scaled))
        abs(scaled[i]-expected) <= max(1e-5delta,rounding+4eps(Float64)) ||
            throw(ArgumentError("support must be uniformly spaced"))
    end
    reward_values = Float64.(vec(collect(rewards)))
    all(isfinite,reward_values) || throw(ArgumentError("rewards must remain finite in Float64"))
    terminal = vec(collect(terminated)) .== 1
    projected = zeros(promote_type(eltype(next_probabilities),Float32),n_atoms,batch_size)
    lo,hi = first(support_values),last(support_values)
    for b in 1:batch_size
        reward = reward_values[b]
        if terminal[b] || iszero(discounts[b])
            _c51_deposit!(projected,b,scaled,exponent,clamp(reward,lo,hi),1.)
            continue
        end
        column = @view next_probabilities[:,b]
        all(x -> isfinite(x) && x>=0,column) ||
            throw(ArgumentError("active next distributions must be finite and nonnegative"))
        isapprox(sum(column),1;atol=1e-4) ||
            throw(ArgumentError("each active next distribution must sum to one"))
        factor = Float64(discounts[b])
        isfinite(factor) && 0<factor<=1 ||
            throw(ArgumentError("active bootstrap discounts must be in [0,1]"))
        for i in 1:n_atoms
            iszero(column[i]) && continue
            shifted = clamp(reward+factor*support_values[i],lo,hi)
            _c51_deposit!(projected,b,scaled,exponent,shifted,column[i])
        end
    end
    return projected
end
