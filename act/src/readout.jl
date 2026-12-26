"""
    fit_full_head!(policy, hidden, actions; ridge=1e-4)

Refit the ordinary 512→14 output projection and bias with zero-latent decoder
features. Columns are time steps from training demonstrations. Actions are in
actuator units. Centering leaves the bias unpenalized. This is a final inference
calibration, separate from the AdamW checkpoint.
"""
function fit_full_head!(p::Policy, hidden::AbstractMatrix, actions::AbstractMatrix; ridge=1e-4)
    p.name === :random || throw(ArgumentError("Expected a policy initialized with random_policy"))
    size(hidden,1)==512 && size(actions,1)==14 ||
        throw(DimensionMismatch("Expected 512 features and 14 action channels"))
    target = normalize_input(p,"action",actions)
    w,b = ridge_head(hidden,target,ridge)
    p.w["action_head.weight"] .= w
    p.w["action_head.bias"] .= b
    p
end

# The original ACT shares one projection across all 100 queries.
function ridge_head(features,y,ridge)
    n = size(features,2)
    n == size(y,2) && n>0 || throw(DimensionMismatch("Unpaired or empty training data"))
    0<ridge<Inf && all(isfinite,features) && all(isfinite,y) ||
        throw(ArgumentError("Invalid ridge inputs"))
    x = Float64.(features)
    target = Float64.(y)
    xc = vec(sum(x,dims=2))/n
    yc = vec(sum(target,dims=2))/n
    x .-= xc
    target .-= yc
    w = if size(x,1) <= n
        cholesky(Symmetric(x*x' + ridge*I)) \ (x*target')
    else
        x * (cholesky(Symmetric(x'*x + ridge*I)) \ target')
    end
    bias = yc - w'*xc
    all(isfinite,Float32.(w)) && all(isfinite,Float32.(bias)) ||
        error("Nonfinite projection")
    Float32.(w), Float32.(bias)
end
