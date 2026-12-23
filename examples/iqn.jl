# julia -O0 --startup-file=no --project=rl examples/iqn.jl
module IQNStudy
using Flux, Random, Printf
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

const START = Float32[1, 0]
const DRAW = Float32[0, 1]
const DISCOUNT = 0.9f0

function records()
    # At START take 0.1 immediately, or wait one step for the lottery.
    # At DRAW either action has the same distribution. Four equiprobable
    # outcomes for each state-action pair give the exact empirical law.
    terminal = fill(NaN32, 2)
    data = Transition{Vector{Float32}}[]
    for reward in (-1, 1, 1, 1)
        push!(data, Transition(START, 1, 0.1, terminal, true))
        push!(data, Transition(START, 2, 0, DRAW, false))
        for action in 1:2
            push!(data, Transition(DRAW, action, reward, terminal, true))
        end
    end
    return data
end

function train()
    rng = MersenneTwister(9891)
    online = IQNNetwork(2, 2; hidden_dim=32, n_cos=8, rng)
    target = deepcopy(online)
    opt = Flux.setup(Flux.Adam(0.005f0), online)
    data = records()
    for k in 1:500
        k == 251 && Flux.adjust!(opt, 0.001f0)
        k == 401 && Flux.adjust!(opt, 0.0003f0)
        stats = iqn_update!(online, target, opt, data; discount=DISCOUNT, delta=0.05,
                           n_quantiles=12, n_target=12, n_select=16, rng)
        @assert isfinite(stats.loss)
        k % 20 == 0 && hard_update!(target, online)
    end
    return online
end

function run()
    isempty(ARGS) || error("expected no arguments")
    model = train()
    # Uniform midpoint quadrature over all fractions and the lowest 20%.
    # The lottery's negative outcome has probability 1/4, so the entire
    # lower fifth of its discounted return is -0.9.
    midpoints = ((1:256) .- 0.5) ./ 256
    for (label, level, truth) in (("mean", 1.0, [0.1, 0.45]), ("lower_20pct", 0.2, [0.1, -0.9]))
        values = vec(iqn_values(model, START, level .* midpoints))
        action = argmax(values)
        @printf("%s safe=%.5f lottery=%.5f reference=(%.2f,%.2f) action=%d\n",
                label, values..., truth..., action)
        @assert action == argmax(truth)
        @assert maximum(abs, values .- truth) < 0.06
    end
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && IQNStudy.run()
