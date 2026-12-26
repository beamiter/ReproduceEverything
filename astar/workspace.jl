# The three indexing strategies share all dense storage. Keep keys concrete
# in each mode so probing a state never needs to box or convert its tuple.
struct _SearchBuffers{T<:AbstractFloat}
    nodes::Vector{Node{T}}
    g_costs::Vector{T}
    parent::Vector{Int}
    closed::Vector{Bool}
    open_set::_OpenHeap{T}
    neighbors::Vector{Node{T}}
end

_SearchBuffers{T}() where {T} = _SearchBuffers{T}(
    Node{T}[], T[], Int[], Bool[], _OpenHeap{T}(Int[], T[], Int[]), Node{T}[],
)

"""
    SearchWorkspace()
    SearchWorkspace{T}()

Scratch space for sequential calls to `search_path(...; workspace=ws)`.
A workspace retains capacity for the largest searches in each indexing
mode. Discard it to release that storage. Each call starts a new search,
and returned paths are independent of the workspace.

Use one workspace per concurrent search. Overlapping calls with the same
workspace, including recursive calls from a predicate, throw an
`ArgumentError`. The default element type is `Float64`. Use the promoted
type of the start, goal and limits for other precisions.
"""
struct SearchWorkspace{T<:AbstractFloat}
    buffers::_SearchBuffers{T}
    bins::Dict{NTuple{4,Int},Int}
    states::Dict{NTuple{4,T},Int}
    incoming::Dict{NTuple{5,T},Int}
    busy::Threads.Atomic{Bool}

    function SearchWorkspace{T}() where {T<:AbstractFloat}
        new{T}(_SearchBuffers{T}(), Dict{NTuple{4,Int},Int}(),
               Dict{NTuple{4,T},Int}(), Dict{NTuple{5,T},Int}(), Threads.Atomic{Bool}(false))
    end
end

SearchWorkspace() = SearchWorkspace{Float64}()

_search_ids(::Nothing, ::K) where {K} = Dict{K,Int}()
_search_ids(ws::SearchWorkspace, ::NTuple{4,Int}) = empty!(ws.bins)
_search_ids(ws::SearchWorkspace{T}, ::NTuple{4,T}) where {T} = empty!(ws.states)
_search_ids(ws::SearchWorkspace{T}, ::NTuple{5,T}) where {T} = empty!(ws.incoming)

function _prepare_search(workspace, start::Node{T}, key, first_cost) where {T}
    ids = _search_ids(workspace, key)
    ids[key] = 1
    buffers = isnothing(workspace) ? _SearchBuffers{T}() : workspace.buffers
    # A successful or budget-limited search often leaves a nonempty heap.
    # A callback can also interrupt a search. Reset every vector before use.
    push!(empty!(buffers.nodes), start)
    push!(empty!(buffers.g_costs), zero(T))
    push!(empty!(buffers.parent), 0)
    push!(empty!(buffers.closed), false)
    empty!(buffers.neighbors)
    heap = buffers.open_set
    empty!(heap.ids)
    empty!(heap.pri)
    push!(empty!(heap.pos), 0)
    _heap_push!(heap, 1, first_cost)
    return ids, buffers
end
