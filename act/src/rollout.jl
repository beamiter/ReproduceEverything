"""Online ACT temporal ensemble. Positive coefficients favor earlier predictions."""
mutable struct Ensemble
    coeff::Float32
    sums::Matrix{Float32}
    weights::Vector{Float32}
    count::Int
end

function Ensemble(coeff::Real=0.01)
    isfinite(Float32(coeff)) && isfinite(100f0 * exp(-99f0 * Float32(coeff))) || throw(ArgumentError("Invalid coefficient"))
    Ensemble(Float32(coeff), zeros(Float32,14,100), zeros(Float32,100), 0)
end

function update!(e::Ensemble, chunk::AbstractMatrix)
    size(chunk) == (14,100) || throw(DimensionMismatch("Expected a 14×100 chunk"))
    for j in 1:100
        w = exp(-e.coeff * min(e.count,100-j))
        @views e.sums[:,j] .+= w .* chunk[:,j]
        e.weights[j] += w
    end
    action = e.sums[:,1] ./ e.weights[1]
    for j in 1:99
        @views e.sums[:,j] .= e.sums[:,j+1]
        e.weights[j] = e.weights[j+1]
    end
    e.sums[:,100] .= 0f0
    e.weights[100] = 0f0
    e.count = min(99,e.count+1)
    action
end

"""
Run up to 300 control steps. With ensembling, query the policy on every step.
Set `stop_on_success=false` to also check continuous left-only retention at the end.
"""
function rollout(env::World, policy::Policy, seed::Integer;
                 horizon::Int=100, max_steps::Int=300, ensemble=nothing, stop_on_success=true)
    1 <= horizon <= 100 && 1 <= max_steps <= 300 || throw(ArgumentError("Invalid rollout length"))
    avg = isnothing(ensemble) ? nothing : Ensemble(ensemble)
    interval = isnothing(avg) ? horizon : 1
    reset!(env,seed)
    poses = [pose(env)]
    actions = Vector{Float32}[]
    rewards = Int[]
    held = 0
    for start in 1:interval:max_steps
        chunk = plan(policy, camera(env), state(env))
        for i in 1:min(interval,max_steps-start+1)
            a = isnothing(avg) ? chunk[:,i] : update!(avg,chunk)
            push!(actions,a)
            push!(rewards,step!(env,a))
            push!(poses,pose(env))
            stop_on_success && rewards[end]==4 && break
            if !stop_on_success
                held = left_holds(env) ? held+1 : 0
            end
        end
        stop_on_success && rewards[end]==4 && break
    end
    summary = (; seed, steps=length(rewards), peak=maximum(rewards),
               total=sum(rewards), success=maximum(rewards)==4)
    if !stop_on_success
        first_success = something(findfirst(==(4),rewards),0)
        summary = (;summary...,first_success,left_hold=held>=10,hold_steps=held)
    end
    (; summary, model=policy.name, interval, ensemble, actions, poses, rewards)
end
