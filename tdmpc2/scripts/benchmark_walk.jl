# Run after scripts/setup.jl --sim-only. Collect one real rollout per
# controller, then time just the policy on the same input sequence.
include("scratch_td.jl")

function sweep(act::F,observations,rounds) where {F}
    for _ in 1:rounds, t in 0:499
        act(observations[t+1],t)
    end
end

function measure(act::F,observations,rounds) where {F}
    sweep(act,observations,1)
    bytes = @allocated sweep(act,observations,1)
    times = [@elapsed(sweep(act,observations,rounds)) for _ in 1:9]
    (;bytes_per_step=bytes/500,ns_per_step=round(Int,1e9*sort!(times)[5]/(500rounds)))
end

function compare(reference::F,name,controller,ep,rounds) where {F}
    out = zeros(6)
    buffered(o,t) = SW.action!(out,controller,o,t)
    for t in 0:499
        o = ep.observations[t+1]
        a = reference(o,t)
        isequal(a,buffered(o,t)) && isequal(a,ep.actions[t+1]) ||
            error("$name mismatch at step $t")
    end
    println(name," score=",ep.score," matched=500/500")
    println("  reference ",measure(reference,ep.observations,rounds))
    println("  buffered  ",measure(buffered,ep.observations,rounds))
end

function benchmark_walk(seed,rounds)
    rounds>0 || throw(ArgumentError("Expected a positive repeat count"))
    dir = joinpath(@__DIR__,"..","results","scratch")
    println("Julia ",VERSION," CPU=",Sys.CPU_NAME," BLAS threads=",BLAS.get_num_threads(),
            " seed=",seed," rounds=",rounds," samples=9")
    policy = SW.load_policy(joinpath(dir,"trained.walk"))
    state = SW.State()
    compare("PPO",SW.Controller(policy),SW.rollout(policy;seed),rounds) do o,t
        SW.action!(state,policy,o,t)
    end
    rise = getrise(joinpath(dir,"td"))
    td = load_policy(joinpath(dir,"td","gait.tdm"))
    compare("TD-MPC2",SW.Controller(rise,td),td_trial(rise,td,seed),rounds) do o,t
        SW.Rise.action!(state,rise,o,t,(x,j)->td_action(td,x,j))
    end
end

abspath(PROGRAM_FILE)==abspath(@__FILE__) &&
    benchmark_walk(parse(Int,get(ARGS,1,"1")),parse(Int,get(ARGS,2,"20")))
