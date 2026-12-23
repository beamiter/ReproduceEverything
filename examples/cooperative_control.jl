# julia -O0 --startup-file=no --project=rl examples/cooperative_control.jl
module CooperativeControl
using Flux, Random, Statistics, Printf
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

const DISCOUNT = 0.9f0
onehot(n, i) = Float32.(1:n .== i)
observations(t, i, j) = hcat(onehot(4, 2(t-1)+i), onehot(4, 2(t-1)+j))
state(t, i, j) = onehot(8, 4(t-1) + 2(i-1) + j)

function dataset()
    # Two agents privately observe a signal and the public stage. Each
    # chooses a signal to report. The more valuable role swaps at stage 2.
    # At the next stage private signals swap, regardless of the reports.
    x = zeros(Float32, 4, 2, 32)
    a = zeros(Int, 2, 32)
    s = zeros(Float32, 8, 32)
    r = zeros(Float32, 32)
    nx, ns = fill(NaN32, size(x)), fill(NaN32, size(s))
    done = falses(32)
    k = 0
    for t in 1:2, i in 1:2, j in 1:2, u in 1:2, v in 1:2
        k += 1
        x[:,:,k] = observations(t,i,j)
        a[:,k] .= (u,v)
        s[:,k] = state(t,i,j)
        w = t == 1 ? 0.75f0 : 0.25f0
        r[k] = w * (u == i) + (1-w) * (v == j)
        done[k] = t == 2
        if !done[k]
            nx[:,:,k] = observations(2,j,i)
            ns[:,k] = state(2,j,i)
        end
    end
    return (;x,a,s,r,nx,ns,done)
end

function train(mixer, data)
    model = (agent=Flux.Dense(zeros(Float32,2,4),false), mixer=mixer)
    target = deepcopy(model)
    opt = Flux.setup(Flux.Adam(0.025f0), model)
    config = DQNConfig(discount=DISCOUNT)
    for k in 1:300
        k == 101 && Flux.adjust!(opt, 0.005f0)
        k == 201 && Flux.adjust!(opt, 0.001f0)
        result = value_decomposition_update!(model, target, opt, data...; config)
        @assert isfinite(result.loss)
        k % 10 == 0 && hard_update!(target, model)
    end
    return model
end

function evaluate(label, model, data)
    (; x,a,s,r,done) = data
    # Four joint actions per state, with every combination enumerated.
    values = joint_action_values(model, x, a, s)
    best = vec(maximum(reshape(values, 4, :); dims=1))
    ids = 1:4:length(r)
    local_actions = decentralized_actions(model.agent, x[:,:,ids])
    chosen = joint_action_values(model, x[:,:,ids], local_actions, s[:,ids])
    gap = maximum(abs, best .- chosen)
    correct = count(eachindex(ids)) do i
        col = ids[i]
        answer = col + argmax(r[col:col+3]) - 1
        local_actions[:,i] == a[:,answer]
    end
    # The optimal last-stage reward is 1 for every pair of signals.
    optimal = r .+ DISCOUNT .* (.!done)
    mae = mean(abs, values .- optimal)
    @printf("%s correct=%d/8 max_joint_gap=%.8g Q_mae=%.8g\n", label, correct, gap, mae)
    flush(stdout)
    @assert gap <= 1e-5 && correct == 8
    return mae
end

function run()
    data = dataset()
    vdn = evaluate("VDN", train(VDNMixer(), data), data)
    mixer = QMIXMixer(2,8; hidden_dim=4, rng=MersenneTwister(9919))
    qmix = evaluate("QMIX", train(mixer, data), data)
    # A shared agent without role IDs and a sum cannot distinguish
    # swapped reports under equal signals. QMIX can assign unequal weights.
    @assert qmix < vdn
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && CooperativeControl.run()
