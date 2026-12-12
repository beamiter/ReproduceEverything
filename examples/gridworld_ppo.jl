# julia --startup-file=no --project=rl examples/gridworld_ppo.jl [--smoke]
# Fixed CPU study with real transitions in the deterministic toy environment.
module GridPPO
using Flux, Random, LinearAlgebra, Statistics, Printf
include("gridworld_dqn.jl")
using .GridWorldStudy.JuliaFunRL
const G = GridWorldStudy
const STATES = hcat(G.feature.(G.CELLS)...)
const INDEX = Dict(cell=>i for (i,cell) in enumerate(G.CELLS))
const STEPS = 12
const EVAL_HORIZON = 16
const REPEATS = 4
const SEEDS = (9621,9622,9623)

# Freeze the policy for one set of rollouts. Precomputing its outputs at
# the 14 possible cells is equivalent to evaluating the deterministic
# actor-critic at each visit. No optimal actions enter the sampled batch.
function collect_rollouts(model,rng)
    output = model(STATES)
    logs = Flux.logsoftmax(output.logits;dims=1)
    probabilities = exp.(logs)
    starts = repeat(G.CELLS,REPEATS)
    shape = (STEPS,length(starts))
    states = fill(NaN32,size(STATES,1),shape...)
    actions = zeros(Int,shape)
    rewards,values,next_values,old = (fill(NaN32,shape) for _ in 1:4)
    terminal,truncated,valid = (falses(shape) for _ in 1:3)
    for (b,start) in enumerate(starts)
        env = G.world(start)
        cell = reset!(env)
        for t in 1:STEPS
            idx = INDEX[cell]
            a = sample_categorical(rng,@view probabilities[:,idx])
            states[:,t,b] .= @view STATES[:,idx]
            actions[t,b],values[t,b],old[t,b] = a,output.values[idx],logs[a,idx]
            cell,reward,done = step!(env,a)
            rewards[t,b],terminal[t,b],valid[t,b] = reward,done,true
            done && break
            next_values[t,b] = output.values[INDEX[cell]]
            truncated[t,b] = t==STEPS
        end
    end
    @assert count(terminal)+count(truncated)==length(starts)
    @assert all(isnan,next_values[terminal])
    advantages,returns = generalized_advantages(rewards,values,next_values,terminal;
        truncated,valid,discount=G.GAMMA,lambda=0.95,normalize=true)
    return (;states,actions,old,values,returns,advantages,valid,
            terminations=count(terminal),truncations=count(truncated))
end

# A finite Markov chain evaluates the sampled policy without Monte Carlo
# error. The horizon applies only to hit probabilities and greedy paths.
function evaluate(model,dist,optimal)
    logits = model(STATES).logits
    p = Flux.softmax(Float64.(logits);dims=1)
    n = length(G.CELLS)
    P = zeros(n,n)
    reward,hit,trap = (zeros(n) for _ in 1:3)
    shortest = reached = 0
    for (i,cell) in enumerate(G.CELLS)
        for a in 1:4
            next,r,done = step!(G.world(cell),a)
            reward[i] += p[a,i]*r
            if done
                hit[i] += p[a,i]*(next==G.GOAL)
                trap[i] += p[a,i]*(next==G.TRAP)
            else
                P[i,INDEX[next]] += p[a,i]
            end
        end
        env = G.world(cell)
        current = reset!(env)
        for t in 1:EVAL_HORIZON
            a = argmax(@view logits[:,INDEX[current]])
            current,_,done = step!(env,a)
            done || continue
            reached += current==G.GOAL
            shortest += current==G.GOAL && t==dist[cell]
            break
        end
    end
    @assert vec(sum(P;dims=2))+hit+trap ≈ ones(n)
    value = (I-Float64(G.GAMMA)*P) \ reward
    @assert all(value .<= vec(maximum(optimal;dims=1)) .+ 1e-9)
    goals = failures = zeros(n)
    remaining = ones(n)
    for _ in 1:EVAL_HORIZON
        goals,failures = hit+P*goals,trap+P*failures
        remaining = P*remaining
    end
    @assert goals+failures+remaining ≈ ones(n)
    @assert all(>=(0),remaining)
    return (;reached,shortest,goal=mean(goals),trap=mean(failures),
            cutoff=mean(remaining),expected=mean(value))
end

function report(tag,seed,stats)
    @printf("%s seed=%d reached=%d/14 shortest=%d/14 goal=%.7f trap=%.7f cutoff=%.5g expected_return=%.7f\n",
        tag,seed,stats.reached,stats.shortest,stats.goal,stats.trap,stats.cutoff,stats.expected)
    flush(stdout)
end

function train(seed,rounds,dist,optimal)
    Random.seed!(seed)
    rng = MersenneTwister(seed+100)
    shuffle = MersenneTwister(seed+200)
    model = ActorCriticNetwork(16,4;hidden_dim=32)
    state = Flux.setup(Flux.Adam(0.003f0),model)
    before = evaluate(model,dist,optimal)
    report("before",seed,before)
    total = updates = clipped = stopped = truncated = 0
    for _ in 1:rounds
        data = collect_rollouts(model,rng)
        stats = ppo_update!(model,state,data.states,data.actions,data.old,data.values,
            data.returns,data.advantages;valid=data.valid,rng=shuffle,epochs=4,batch_size=64,
            max_grad_norm=0.5,target_kl=0.025,clip_ratio=0.2,value_clip=0.2,
            value_coefficient=0.5,entropy_coefficient=0.01)
        @assert stats.samples==count(data.valid)
        @assert stats.updates==stats.epochs*cld(stats.samples,64)
        @assert stats.initial.approximate_kl < 1e-9
        @assert all(isfinite,stats.final)
        total += stats.samples
        updates += stats.updates
        stopped += stats.early_stopped
        clipped += stats.clipped_steps
        truncated += data.truncations
    end
    after = evaluate(model,dist,optimal)
    report("after",seed,after)
    println("budget seed=",seed," rounds=",rounds," episodes=",rounds*REPEATS*length(G.CELLS),
            " truncated=",truncated," steps=",total," updates=",updates,
            " clipped_gradients=",clipped," early_stops=",stopped)
    flush(stdout)
end

function run()
    isempty(ARGS) || ARGS==["--smoke"] || error("use --smoke for two rollout rounds")
    BLAS.set_num_threads(1)
    dist,optimal = G.oracle()
    println("Julia=",VERSION," Flux=",pkgversion(Flux)," threads=",Threads.nthreads(),
            " BLAS=",BLAS.get_num_threads()," optimal_return=",mean(maximum(optimal;dims=1)))
    for seed in (isempty(ARGS) ? SEEDS : (first(SEEDS),))
        train(seed,isempty(ARGS) ? 60 : 2,dist,optimal)
    end
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && GridPPO.run()
