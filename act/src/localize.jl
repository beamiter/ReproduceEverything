# Top camera from gym-aloha's scene.xml. The camera is at (0, 0.6, 0.8),
# looking straight down. At reset the 4 cm cube is axis aligned, z = 5 cm.
const RESET_METRES_PER_PIXEL = (0.8 - 0.05 - 0.02) * tand(78/2) / 240

@inline function _red_excess(rgb, i, j)
    Int(rgb[1,i,j]) - max(Int(rgb[2,i,j]), Int(rgb[3,i,j]))
end

# A moving finger can split a row. The cut edges lie inside the silhouette.
# Find the outermost cluster of four aligned ends, if one remains visible.
function _aligned_edge!(edges;rev)
    sort!(edges;rev)
    i = findfirst(i -> abs(edges[i]-edges[i+3]) <= 0.25, 1:length(edges)-3)
    isnothing(i) ? nothing : edges[i+2]
end

# The visible side faces bias a centroid toward the optical axis. In the
# reset quadrant, the right and bottom silhouette edges belong to the top
# face. Estimate each independently (the second pass swaps image axes).
function _outer_edge(rgb, u, v; scale=RESET_METRES_PER_PIXEL, margin=0.0, occluded=false)
    edges = Float64[]
    starts = Float64[]
    # Include 12 px for the silhouette and extra space for a horizontal bump.
    extra = ceil(Int,margin/scale)
    for j in v-12-extra:v+94+extra
        width = 0
        previous = last = 0
        for i in u-12-extra:u+94+extra
            excess = _red_excess(rgb,i,j)
            if excess >= 20
                width += 1
                previous, last = last, excess
            else
                # The top spans 16.2 pixels. The visible side adds up to ~4.
                if (occluded ? 2 : 14) <= width <= 23
                    # The last red pixel is partly covered. Compare chroma
                    # with its full neighbour and snap to the 4 MSAA samples.
                    frac = clamp(round(4last/previous), 1, 4)/4
                    push!(edges, i-2-u+frac)
                    if occluded
                        a = i-width
                        coverage = clamp(round(4*_red_excess(rgb,a,j)/_red_excess(rgb,a+1,j)),1,4)/4
                        push!(starts, a-u-coverage)
                    end
                end
                width = 0
            end
        end
    end
    if occluded
        8 <= length(edges) <= 48 || throw(ArgumentError("Missing or ambiguous cube"))
        edge = _aligned_edge!(edges;rev=true)
        if isnothing(edge)
            # When the far side is completely hidden, the opposite edge
            # projects from the base of the settled cube (unless it crosses
            # the optical axis, in which case it projects from the top).
            near = _aligned_edge!(starts;rev=false)
            isnothing(near) && throw(ArgumentError("Cube has no visible edge"))
            centre = near * (near > 0 ? 0.8*tand(78/2)/240 : scale) + 0.02
        else
            centre = edge * scale - 0.02
        end
    else
        12 <= length(edges) <= 24 || throw(ArgumentError("Missing or ambiguous cube"))
        edge = partialsort!(edges, cld(length(edges),2))
        count(x -> abs(x-edge) <= 0.75, edges) >= 12 ||
            throw(ArgumentError("Cube has no consistent outer edge"))
        centre = edge * scale - 0.02
    end
    -0.002-margin <= centre <= 0.202+margin || throw(ArgumentError("Cube outside search region"))
    clamp(centre,-margin,0.2+margin)
end

"""
    locate_cube(rgb) -> (x, y)

Locate the red cube centre in metres from an ALOHA top-camera reset image
(RGB bytes, 3 × 640 × 480). The fixed depth is valid before the first
physics step only. Reject missing or ambiguous silhouettes.
"""
function locate_cube(rgb::AbstractArray{UInt8,3})
    size(rgb) == (3,640,480) || throw(DimensionMismatch("Expected 3×640×480 top RGB"))
    Base.require_one_based_indexing(rgb)
    x = _outer_edge(rgb,320,240)
    y = 0.6 - _outer_edge(PermutedDimsArray(rgb,(1,3,2)),240,320)
    (x,clamp(y,0.4,0.6))
end
