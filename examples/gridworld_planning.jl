# julia --startup-file=no --project=rl examples/gridworld_planning.jl
module GridWorldPlanning
using Random
include("gridworld_dqn.jl")
using .GridWorldStudy.JuliaFunRL
const G = GridWorldStudy

# Independently integrate the epsilon-greedy behavior policy over all actions.
function residual(agent, transitions)
    return maximum(transitions) do (s,a,r,next,done)
        target = Float64(r)
        if !done
            values = agent.q[next]
            greedy = values .== maximum(values)
            probabilities = agent.epsilon/4 .+ (1-agent.epsilon) .* greedy ./ sum(greedy)
            target += agent.discount * sum(probabilities .* values)
        end
        abs(agent.q[s][a] - target)
    end
end

function run()
    transitions = map(Iterators.product(1:4,G.CELLS)) do (a,s)
        next,r,done = step!(G.world(s),a)
        return (s,a,r,next,done)
    end
    dist, reference = G.oracle()
    for (rule,epsilon,plans,sweeps) in ((:q,0,0,1),(:dyna,0,20,1),(:q,0,0,4),
                                         (:dyna,0,20,4),(:expected,0.1,0,40))
        agent = TabularAgent(;learning_rate=1,discount=G.GAMMA,epsilon,rng=MersenneTwister(9830))
        model = DynaQModel(agent)
        for _ in 1:sweeps, transition in transitions
            if rule == :dyna
                dyna_q_update!(agent,model,transition...;planning_steps=plans)
            elseif rule == :expected
                expected_sarsa_update!(agent,transition...)
            else
                q_learning_update!(agent,transition...)
            end
        end
        count = length(transitions) * sweeps
        err = residual(agent,transitions)
        println(rule," observed=",count," planning=",count*plans," policy_residual=",err)
        score = G.assess(string(rule),s->agent.q[s],dist,reference)
        if rule == :dyna && sweeps == 4
            @assert length(model)==length(transitions)
            @assert score.shortest==length(G.CELLS) && score.max_error < 1e-5
        elseif rule == :expected
            @assert err < 1e-5 && score.shortest==length(G.CELLS)
        end
    end
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && GridWorldPlanning.run()
