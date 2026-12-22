"""Streaming checkpoint selection using a fixed grid transition model and supplied Q tables."""
module GridWorldPicker
export Picker, update!

struct Snapshot
    update::Int
    q::Matrix{Float64}
    actions::Vector{Int}
    payload::Any
end

mutable struct Picker
    cells::Vector{Tuple{Int,Int}}
    edges::Matrix{Int}  # 0 is goal, -1 is trap, positive entries are state indices.
    rule::Symbol
    last_update::Int
    first_update::Int
    latest::Union{Nothing,Snapshot}
    best::Union{Nothing,Snapshot}
    best_residual::Float64
end

"""
    Picker(size, trap, goal; rule=:graph)

Use one picker per training trajectory. Coordinates are one-based, moves
are up/down/left/right with clamped walls, and rewards and discount match
the GridWorld study. Graph eligibility guarantees goal reachability on this
deterministic map. It does not require the shortest possible path.
"""
function Picker(size,trap,goal;rule=:graph)
    rule in (:graph,:ascent,:residual) || throw(ArgumentError("unknown selection rule"))
    length(size)==length(trap)==length(goal)==2 || throw(ArgumentError("expected two-dimensional grid coordinates"))
    all(x -> x isa Integer && !(x isa Bool) && x>0,size) || throw(ArgumentError("invalid grid size"))
    for cell in (trap,goal)
        all(i -> cell[i] isa Integer && !(cell[i] isa Bool) && 1<=cell[i]<=size[i],1:2) ||
            throw(ArgumentError("terminal outside grid"))
    end
    prod(big.(size)) <= div(typemax(Int),4) || throw(ArgumentError("grid is too large"))
    size,trap,goal = Tuple(Int.(size)),Tuple(Int.(trap)),Tuple(Int.(goal))
    trap!=goal || throw(ArgumentError("goal and trap must differ"))
    cells = [(r,c) for c in 1:size[2] for r in 1:size[1] if (r,c)!=trap && (r,c)!=goal]
    isempty(cells) && throw(ArgumentError("grid needs a nonterminal cell"))
    indices = Dict(cell=>i for (i,cell) in enumerate(cells))
    directions = ((-1,0),(1,0),(0,-1),(0,1))
    edges = Matrix{Int}(undef,4,length(cells))
    for (i,cell) in enumerate(cells), (a,d) in enumerate(directions)
        next = (clamp(cell[1]+d[1],1,size[1]),clamp(cell[2]+d[2],1,size[2]))
        edges[a,i] = next==goal ? 0 : next==trap ? -1 : indices[next]
    end
    Picker(cells,edges,rule,0,0,nothing,nothing,Inf)
end

function graph_safe(edges,actions)
    # Each node transitions from unseen to active to solved at most once.
    status = zeros(UInt8,length(actions))
    path = Int[]
    for start in eachindex(actions)
        status[start]==2 && continue
        empty!(path)
        current = start
        while current>0 && status[current]==0
            status[current]=1
            push!(path,current)
            current=edges[actions[current],current]
        end
        (current==-1 || (current>0 && status[current]==1)) && return false
        for node in path
            status[node]=2
        end
    end
    return true
end

function diagnostics(q,edges)
    n = size(q,2)
    actions = [argmax(view(q,:,i)) for i in 1:n]
    values = [q[actions[i],i] for i in 1:n]
    gamma,reward = Float64(0.9f0),Float64(-0.02f0)
    residual = 0.
    violations = 0
    for i in 1:n
        for a in 1:4
            next = edges[a,i]
            target = next==0 ? 1. : next==-1 ? -1. : reward+gamma*values[next]
            residual = max(residual,abs(target-q[a,i]))
        end
        next = edges[actions[i],i]
        violations += next==-1 || (next>0 && values[next]<=values[i])
    end
    isfinite(residual) || throw(ArgumentError("Bellman residual overflows Float64"))
    return (;actions,residual,violations,cycle_safe=graph_safe(edges,actions))
end

"""
    update!(picker,k,Q;payload=nothing)

Process one strictly increasing positive update. Q is action × nonterminal state,
with cells in column-major order. Copies Q and payload, retaining the earliest
minimum residual eligible snapshot. Until one qualifies, returns the latest.
The returned snapshot is also copied so callers cannot mutate retained state.
Eligibility uses graph safety, strict greedy value ascent, or every candidate,
according to `rule=:graph`, `:ascent`, or `:residual`.
"""
function update!(picker::Picker,k,Q::AbstractMatrix{<:Real};payload=nothing)
    k isa Integer && !(k isa Bool) && 0<k<=typemax(Int) && k>picker.last_update ||
        throw(ArgumentError("updates must be positive and strictly increasing"))
    size(Q)==size(picker.edges) || throw(DimensionMismatch("Q must have four actions and one column per nonterminal cell"))
    q = Matrix{Float64}(Q)
    all(isfinite,q) || throw(ArgumentError("Q must be finite in Float64"))
    info = diagnostics(q,picker.edges)
    eligible = picker.rule==:residual || (picker.rule==:graph ? info.cycle_safe : info.violations==0)
    snapshot = Snapshot(Int(k),q,info.actions,deepcopy(payload))
    if eligible && (picker.best===nothing || info.residual<picker.best_residual)
        picker.best = snapshot
        picker.best_residual = info.residual
    end
    picker.latest = snapshot
    picker.last_update = Int(k)
    picker.first_update==0 && (picker.first_update=Int(k))
    fallback = picker.best===nothing
    picked = deepcopy(fallback ? snapshot : picker.best)
    return (;picked=(;update=picked.update,q=picked.q,actions=picked.actions,payload=picked.payload),
            residual=info.residual,eligible,fallback,cycle_safe=info.cycle_safe,violations=info.violations)
end
end
