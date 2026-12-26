# Top camera from gym-aloha's scene.xml. The camera is at (0, 0.6, 0.8),
# looking straight down. At reset the 4 cm cube is axis aligned, z = 5 cm.
const RESET_METRES_PER_PIXEL = (0.8 - 0.05 - 0.02) * tand(78/2) / 240

@inline function _red_excess(rgb, i, j)
    Int(rgb[1,i,j]) - max(Int(rgb[2,i,j]), Int(rgb[3,i,j]))
end

# The visible side faces bias a centroid toward the optical axis. In the
# reset quadrant, the right and bottom silhouette edges belong to the top
# face. Estimate each independently (the second pass swaps image axes).
function _outer_edge(rgb, u, v)
    edges = Float64[]
    # Search the projection of the spawn square, with 12 px of margin.
    for j in v-12:v+94
        width = 0
        previous = last = 0
        for i in u-12:u+94
            excess = _red_excess(rgb,i,j)
            if excess >= 20
                width += 1
                previous, last = last, excess
            else
                # The top spans 16.2 pixels. The visible side adds up to ~4.
                if 14 <= width <= 23
                    # The last red pixel is partly covered. Compare chroma
                    # with its full neighbour and snap to the 4 MSAA samples.
                    frac = clamp(round(4last/previous), 1, 4)/4
                    push!(edges, i-2-u+frac)
                end
                width = 0
            end
        end
    end
    12 <= length(edges) <= 24 || throw(ArgumentError("Missing or ambiguous reset cube"))
    edge = partialsort!(edges, cld(length(edges),2))
    count(x -> abs(x-edge) <= 0.75, edges) >= 12 ||
        throw(ArgumentError("Reset cube has no consistent outer edge"))
    centre = edge * RESET_METRES_PER_PIXEL - 0.02
    -0.002 <= centre <= 0.202 || throw(ArgumentError("Cube outside reset region"))
    clamp(centre,0.0,0.2)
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
