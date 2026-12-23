# julia -O0 --startup-file=no --project=rl examples/imitation.jl
module ImitationStudy
using Flux, Random, LinearAlgebra
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

# A two-step decision tree. The first action chooses the branch. Both
# branches terminate after the second action. No transition carries reward.
const STATES = Float32[1 0 0; 0 1 0; 0 0 1]
const TERMINAL = fill(NaN32, 3)
const EPISODES = 64
const TEMPERATURE = 0.1f0
const ROUNDS = 240

function collect_episodes(probabilities, rng)
    data = Transition{Vector{Float32}}[]
    for _ in 1:EPISODES
        a = sample_categorical(rng, probabilities[:, 1])
        branch = 1 + a
        b = sample_categorical(rng, probabilities[:, branch])
        push!(data, Transition(STATES[:, 1], a, 0, STATES[:, branch], false))
        push!(data, Transition(STATES[:, branch], b, 0, TERMINAL, true))
    end
    return data
end

# Exact probability of matching both expert choices, without sampling.
match_probability(p) = p[2, 1] * p[1, 3]
table() = Dense(zeros(Float32, 2, 3), false)

function run()
    BLAS.set_num_threads(1)
    init = Float32[0 1 1; 1 0 0]
    demos = collect_episodes(init, MersenneTwister(9100))
    sqil_rng, gail_rng = MersenneTwister(9101), MersenneTwister(9102)
    q, policy, discriminator = table(), table(), table()
    target = deepcopy(q)
    q_opt = Flux.setup(Descent(1f0), q)
    p_opt = Flux.setup(Descent(2f0), policy)
    d_opt = Flux.setup(Descent(2f0), discriminator)
    sqil_policy() = softmax(q(STATES) ./ TEMPERATURE; dims=1)
    gail_policy() = softmax(policy(STATES); dims=1)
    initial = match_probability(gail_policy())
    @assert initial == match_probability(sqil_policy()) == 0.25
    for _ in 1:ROUNDS
        # Use a fresh balanced learner batch for SQIL. GAIL also needs
        # fresh episodes because its policy update is on-policy.
        replay = collect_episodes(sqil_policy(), sqil_rng)
        rollout = collect_episodes(gail_policy(), gail_rng)
        sqil_update!(q, target, q_opt, demos, replay;
                     discount=0.9, temperature=TEMPERATURE, tau=0.2)
        gail_update!(policy, discriminator, p_opt, d_opt, demos, rollout;
                     discount=0.9, entropy_coefficient=0.01)
    end
    sqil, gail = match_probability(sqil_policy()), match_probability(gail_policy())
    println("rounds=", ROUNDS, " episodes_per_round=", EPISODES, " expert_episodes=", EPISODES)
    println("exact P(actions=(2,1)) initial=", initial, " SQIL=", sqil, " GAIL=", gail)
    @assert sqil > 0.9 && gail > 0.9
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && ImitationStudy.run()
