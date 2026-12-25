#!/usr/bin/env julia
module NablaAverage

using JSON3, MotionControl, SHA

const HELP = """
Usage: julia --project=motion motion/scripts/nabla_average.jl RUN DECAY OUT.jls [UPDATE]

Rebuild an inference policy from a trusted NablaMimic run saved with
--save-every 1. RUN contains report.json. Use the current online weights at
the first update and exponential averaging thereafter. UPDATE defaults to
the last update. DECAY is in [0,1). Zero recovers the online checkpoint.
If DECAY matches --policy-ema, check every saved average up to UPDATE.
This reads Julia serialized files. Only use checkpoints you trust.
"""

function validate(p)
    p.method === :nablamimic || error("expected a NablaMimic checkpoint")
    all(k -> all(isfinite,getfield(p.head,k)),fieldnames(typeof(p.head))) ||
        error("nonfinite controller settings")
    b = p.base
    for m in (b.sensor_moments,b.goal_moments)
        m.count >= 0 && size(m.average) == size(m.variance) &&
            all(isfinite,m.average) && all(x -> isfinite(x) && x >= 0,m.variance) ||
            error("invalid normalization statistics")
    end
    Mimic.leaves!(b.parameters,b.parameters) do a,_
        all(isfinite,a) || error("nonfinite network weights")
    end
    return p
end

function check_layout(a,b)
    typeof(a) == typeof(b) && typeof(a.head) == typeof(b.head) &&
        all(k -> getfield(a.head,k) == getfield(b.head,k), fieldnames(typeof(a.head))) ||
        error("incompatible controller or policy")
    x,y = a.base,b.base
    fields = (:goal_frames,:goal_stride,:action_clip,:representation,:state)
    all(k -> getfield(x,k) == getfield(y,k),fields) || error("incompatible policy settings")
    for key in (:sensor_moments,:goal_moments)
        size(getfield(x,key).average) == size(getfield(y,key).average) ||
            error("incompatible normalization dimensions")
    end
    Mimic.leaves!(x.parameters,y.parameters) do prev,next
        size(prev) == size(next) || error("incompatible network dimensions")
    end
end

function check_average(expected,saved,i)
    check_layout(expected,saved)
    x,y = expected.base,saved.base
    x.parameters == y.parameters || error("averaged weights differ at update $i")
    for key in (:sensor_moments,:goal_moments)
        m,n = getfield(x,key),getfield(y,key)
        m.count == n.count && m.average == n.average && m.variance == n.variance ||
            error("normalization differs at update $i")
    end
end

function rebuild(folder,decay::Float32,iteration=nothing)
    0 <= decay < 1 || error("expected decay in [0, 1)")
    r = JSON3.read(read(joinpath(folder,"report.json"),String))
    r.name == "nablamimic" && r.updates == length(r.history) || error("expected a NablaMimic run")
    n = r.updates
    last = something(iteration,n)
    1 <= last <= n || error("requested update outside training run")
    haskey(r,:snapshots) && r.snapshots.every == 1 && r.snapshots.iterations == 1:n-1 ||
        error("expected all snapshots from --save-every 1")
    original = Float32(get(r.nabla_update,:policy_ema,0))
    paired = haskey(r,:online)
    0 <= original < 1 && paired == (original > 0) || error("inconsistent online policy metadata")
    verify = paired && decay == original
    previous = nothing
    for i in 1:last
        dir = i == n ? folder : joinpath(folder,"snapshots",string(i))
        path = joinpath(dir,paired ? "online.jls" : "policy.jls")
        isfile(path) || error("missing online checkpoint for update $i")
        policy = validate(Mimic.load_policy(path))
        if i > 1
            check_layout(previous,policy)
            # Reuse the newest checkpoint including both normalization
            # statistics. Only its neural parameters should be averaged.
            Mimic.leaves!(previous.base.parameters,policy.base.parameters) do prev,next
                @. next = decay * prev + (1f0 - decay) * next
            end
        end
        if verify
            saved = validate(Mimic.load_policy(joinpath(dir,"policy.jls")))
            check_average(policy,saved,i)
        end
        previous = policy
    end
    return (; policy=previous, iteration=last, verified=verify ? last : 0)
end

function main(args)
    args == ["--help"] && return print(HELP)
    length(args) in (3,4) || error(HELP)
    folder,d,out = args[1:3]
    (ispath(out) || islink(out)) && error("choose a fresh output path")
    decay = parse(Float32,d)
    stop = length(args) == 4 ? parse(Int,args[4]) : nothing
    (; policy,iteration,verified) = rebuild(folder,decay,stop)
    parent = dirname(abspath(out))
    mkpath(parent)
    mktempdir(parent) do tmp
        path = Mimic.save_policy(joinpath(tmp,"policy.jls"),policy)
        check_average(policy,Mimic.load_policy(path),iteration)
        mv(path,out)
    end
    result = (; iteration, decay, verified, sha256=bytes2hex(open(sha256,out)))
    println(JSON3.write(result))
    return result
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
