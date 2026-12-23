# julia --startup-file=no --project=rl examples/gridworld_quantile.jl [--smoke]
module GridWorldQuantile
using Flux, LinearAlgebra, Printf
include("gridworld_dqn.jl")
using .GridWorldStudy.JuliaFunRL
const G = GridWorldStudy

function train(n, updates)
    # A one-hot feature and a bias-free head keep the 56 state-action
    # distributions independent. No shortest-path information enters training.
    data = G.dataset()
    model = Flux.Chain(Flux.Dense(zeros(Float32, 4n, prod(G.GRID)), false),
                       x -> reshape(x, n, 4, :))
    target = deepcopy(model)
    # Each parameter appears once. Cancel the mean over the full batch.
    opt = Flux.setup(Flux.Descent(Float32(length(data))), model)
    config = DQNConfig(discount=G.GAMMA, double_q=true)
    for k in 1:updates
        loss, errors = quantile_dqn_update!(model, target, opt, data; config)
        @assert isfinite(loss) && all(isfinite, errors)
        k % 4 == 0 && hard_update!(target, model)
    end
    return model
end

function run()
    isempty(ARGS) || ARGS == ["--smoke"] || error("only --smoke is supported")
    BLAS.set_num_threads(1)
    n, updates = isempty(ARGS) ? (8, 240) : (4, 120)
    model = train(n, updates)
    # Under the greedy policy this world is deterministic. Every quantile
    # should converge to the same return, not merely the correct mean.
    dist, reference = G.oracle()
    z = model(stack(G.feature.(G.CELLS)))
    deviation = maximum(abs, z .- reshape(reference, 1, size(reference)...))
    @printf("QR-DQN quantiles=%d updates=%d max_quantile_error=%.8g\n", n, updates, deviation)
    q(s) = vec(quantile_expected_values(model(G.feature(s))))
    result = G.assess("Double QR-DQN", q, dist, reference)
    @assert result.shortest == length(G.CELLS)
    @assert deviation < 1e-3
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && GridWorldQuantile.run()
