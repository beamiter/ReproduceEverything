# expm1(d)-d loses its leading quadratic term when d is tiny. Use the
# series locally and the direct expression when cancellation is harmless.
function _kl_term(d)
    abs(d) < 1e-3 && return d^2 * (1/2 + d*(1/6 + d*(1/24 + d*(1/120 + d/720))))
    return d==Inf ? d : expm1(d)-d
end

# min(r*A, clamp(r)*A) clips only the upper tail for a positive A
# and only the lower tail for a negative A. Never build an overflowing
# ratio for a clipped or zero contribution, even in the backward pass.
function _surrogate_term(logratio,advantage,clip)
    iszero(advantage) && return zero(logratio)
    if advantage>0 && logratio>log1p(clip)
        return (1+clip)*advantage
    elseif advantage<0 && clip<1 && logratio<log1p(-clip)
        return (1-clip)*advantage
    end
    if abs(logratio)>700
        return sign(advantage)*exp(logratio+log(abs(advantage)))
    end
    return exp(logratio)*advantage
end

# A blocked action has p=0 and logp=-Inf. Set its log factor to zero
# before multiplication so both the entropy and its gradient are finite.
function _masked_log_product(probabilities, log_values)
    return probabilities .* ifelse.(iszero.(probabilities),zero(eltype(log_values)),log_values)
end

function _categorical_logprobs(logits)
    all(x -> isfinite(x) || x == -Inf, logits) &&
        all(any(isfinite.(logits);dims=1)) ||
        throw(ArgumentError("each distribution needs a finite score and may mask actions with -Inf"))
    return logsoftmax(eltype(logits)===Float16 ? Float32.(logits) : logits;dims=1)
end
