"""
    OptionCriticAgent(n_states,n_options,n_actions; discount=0.99,epsilon=0.1,
        critic_lr=0.1,policy_lr=0.01,termination_lr=0.01,termination_margin=0.01,
        policy_groups=nothing,rng=Random.default_rng())

Discrete tabular Option-Critic with all options available in every state.
`q` and `termination_logits` have shape options × states. Intra-option
softmax logits have shape actions × options × groups. By default each
state is its own group. Supply one group ID per state (1:G, all used) to
tie only the action policies across states. All parameters start at zero.
"""
struct OptionCriticAgent{R<:AbstractRNG}
    q::Matrix{Float64}
    policy_logits::Array{Float64,3}
    termination_logits::Matrix{Float64}
    policy_groups::Vector{Int}
    discount::Float64
    epsilon::Float64
    critic_lr::Float64
    policy_lr::Float64
    termination_lr::Float64
    termination_margin::Float64
    rng::R
end

function _oc_parameter(name,x,lo,hi)
    x isa Real && !(x isa Bool) && isfinite(Float64(x)) && lo <= x <= hi ||
        throw(ArgumentError("invalid $name"))
    return Float64(x)
end

function OptionCriticAgent(n_states::Integer,n_options::Integer,n_actions::Integer;
                           discount=0.99,epsilon=0.1,critic_lr=0.1,policy_lr=0.01,
                           termination_lr=0.01,termination_margin=0.01,
                           policy_groups=nothing,rng::AbstractRNG=Random.default_rng())
    s = _positive_integer("n_states",n_states)
    o = _positive_integer("n_options",n_options)
    a = _positive_integer("n_actions",n_actions)
    groups = if isnothing(policy_groups)
        collect(1:s)
    else
        policy_groups isa AbstractVector && length(policy_groups) == s ||
            throw(DimensionMismatch("expected one policy group per state"))
        all(i -> i isa Integer && !(i isa Bool) && 1 <= i <= s,policy_groups) &&
            length(unique(policy_groups)) == maximum(policy_groups) ||
            throw(ArgumentError("policy group IDs must be consecutive from 1"))
        collect(Int,policy_groups)
    end
    gamma = _oc_parameter("discount",discount,0,1)
    eps = _oc_parameter("epsilon",epsilon,0,1)
    eta_q = _oc_parameter("critic_lr",critic_lr,0,1)
    eta_p = _oc_parameter("policy_lr",policy_lr,0,Inf)
    eta_t = _oc_parameter("termination_lr",termination_lr,0,Inf)
    margin = _oc_parameter("termination_margin",termination_margin,0,Inf)
    return OptionCriticAgent(zeros(o,s),zeros(a,o,maximum(groups)),zeros(o,s),
                             groups,gamma,eps,eta_q,eta_p,eta_t,margin,rng)
end

function _oc_id(i,n)
    i isa Integer && !(i isa Bool) || throw(ArgumentError("expected an integer ID"))
    checkbounds(1:n,i)
    return Int(i)
end

function _oc_row(agent,state)
    s = _oc_id(state,size(agent.q,2))
    row = view(agent.q,:,s)
    all(isfinite,row) || throw(ArgumentError("option values must be finite"))
    return row
end

"""Action probabilities for the active option in a state."""
function option_policy(agent::OptionCriticAgent,state,option)
    s = _oc_id(state,size(agent.q,2))
    o = _oc_id(option,size(agent.q,1))
    logits = view(agent.policy_logits,:,o,agent.policy_groups[s])
    all(isfinite,logits) || throw(ArgumentError("policy logits must be finite"))
    return softmax(logits)
end

function _oc_beta(agent,state,option)
    s = _oc_id(state,size(agent.q,2))
    o = _oc_id(option,size(agent.q,1))
    z = agent.termination_logits[o,s]
    isfinite(z) || throw(ArgumentError("termination logits must be finite"))
    # Evaluate both sigmoid and its derivative without exponentiating |z|.
    e = exp(-abs(z))
    return (z >= 0 ? 1/(1+e) : e/(1+e)), e/(1+e)^2
end

"""Probability of ending the current option on *arrival* in state."""
option_termination(agent::OptionCriticAgent,state,option) = first(_oc_beta(agent,state,option))

"""Choose an initial or replacement option. Greedy ties take the first ID."""
function select_option(agent::OptionCriticAgent,state; explore::Bool=true)
    row = _oc_row(agent,state)
    if explore && agent.epsilon > 0 && rand(agent.rng) < agent.epsilon
        return rand(agent.rng,eachindex(row))
    end
    return argmax(row)
end

"""Sample a primitive action from the current option, or choose its mode."""
function option_action(agent::OptionCriticAgent,state,option; deterministic::Bool=false)
    p = option_policy(agent,state,option)
    return deterministic ? argmax(p) : sample_categorical(agent.rng,p)
end

"""
    next_option(agent,option,next_state,terminated; deterministic=false,explore=!deterministic)

After a primitive step, sample termination and reselect only if the
option ends. Return `(;option,ended)`. Reselection can pick the same ID.
An environment terminal returns `option=nothing` without reading next_state.
Deterministic evaluation ends at beta >= 0.5 and defaults to greedy selection.
"""
function next_option(agent::OptionCriticAgent,option,next_state,terminated::Bool;
                     deterministic::Bool=false,explore::Bool=!deterministic)
    o = _oc_id(option,size(agent.q,1))
    terminated && return (;option=nothing,ended=true)
    beta = option_termination(agent,next_state,o)
    ended = deterministic ? beta >= 0.5 : rand(agent.rng) < beta
    chosen = ended ? select_option(agent,next_state;explore) : o
    return (; option=chosen,ended)
end

"""
    option_critic_gradients(agent,state,option,action,reward,next_state,terminated)

Compute one-step Option-Critic semi-gradients without mutation. Sample the
primitive action from the active option. A greedy option-level backup uses
the *probability* of termination, independently of the sampled decision.
The critic minimizes half squared TD error with a frozen target. The
intra-option actor uses the detached TD error as its advantage estimate.
The arrival termination objective is gamma * beta * (Q_option - max Q +
margin), with fixed values. A positive margin encourages persistence
when options are nearly tied. It does not modify the environment reward.
"""
function option_critic_gradients(agent::OptionCriticAgent,state,option,action,
                                 reward::Real,next_state,terminated::Bool)
    p = option_policy(agent,state,option)
    a = _oc_id(action,length(p))
    current = _oc_row(agent,state)[option]
    target = Float64(reward)
    isfinite(target) || throw(ArgumentError("reward must be finite"))
    termination_gradient = 0.0
    if !terminated && !iszero(agent.discount)
        q = _oc_row(agent,next_state)
        beta, derivative = _oc_beta(agent,next_state,option)
        best = maximum(q)
        target += agent.discount*((1-beta)*q[option] + beta*best)
        termination_gradient = agent.discount*derivative*(q[option]-best+agent.termination_margin)
    end
    td_error = target-current
    all(isfinite,(td_error,termination_gradient)) ||
        throw(ArgumentError("non-finite Option-Critic gradient"))
    # Derivatives of -stopgrad(delta)*log pi(a | s,o).
    p[a] -= 1
    return (;target,td_error,q_gradient=-td_error,policy_gradient=td_error .* p,termination_gradient)
end

"""
    option_critic_update!(agent,state,option,action,reward,next_state,terminated)

Update the current option value and action logits, and its termination
logit at the nonterminal successor. All three gradients use the same
pre-update snapshot, even on self-loops. Return the pre-update terms from
`option_critic_gradients`. Set any learning rate to zero to freeze that part.
"""
function option_critic_update!(agent::OptionCriticAgent,state,option,action,
                               reward::Real,next_state,terminated::Bool)
    g = option_critic_gradients(agent,state,option,action,reward,next_state,terminated)
    row = view(agent.policy_logits,:,option,agent.policy_groups[state])
    params = row .- agent.policy_lr .* g.policy_gradient
    value = (1-agent.critic_lr)*agent.q[option,state] + agent.critic_lr*g.target
    bootstrap = !terminated && !iszero(agent.discount)
    z = bootstrap ? agent.termination_logits[option,next_state] -
                    agent.termination_lr*g.termination_gradient : 0.0
    all(isfinite,params) && isfinite(value) && isfinite(z) ||
        throw(ArgumentError("non-finite Option-Critic update"))
    agent.q[option,state] = value
    row .= params
    bootstrap && (agent.termination_logits[option,next_state] = z)
    return g
end
