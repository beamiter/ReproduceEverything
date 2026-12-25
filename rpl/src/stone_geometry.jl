# FALCON moves the lower vertices toward steep edges to form near-vertical
# stone walls. A MuJoCo heightfield instead interpolates a slope down to
# the pit. Its internal triangle seams also affect the 5 mm foot spheres.
# Construct collision boxes from the same height samples used by the scan.
function _stone_surfaces(z)
    nx,ny = size(z) .- 1
    top = Matrix{eltype(z)}(undef,2nx,2ny)
    @inbounds for j in 1:ny, i in 1:nx
        a,b = z[i,j],z[i+1,j]
        c,d = z[i,j+1],z[i+1,j+1]
        # Only full high quads support feet. Never extend a stone into
        # a missing cell. At touching lanes with different elevations,
        # meet at the midpoint using each quarter's nearest vertex.
        # Holosoma's void mask uses -0.15 m. Adjacent tiles have
        # independent pit depths, so keep each cell's own pit floor.
        low = min(a,b,c,d)
        if low < -0.15f0
            a = b = c = d = low
        end
        top[2i-1,2j-1] = a
        top[2i,  2j-1] = b
        top[2i-1,2j  ] = c
        top[2i,  2j  ] = d
    end
    return top,minimum(z)
end

function _stone_geometry(t::Terrain)
    top,pit = _stone_surfaces(t.heights)
    nx,ny = size(top)
    rows,cols = size(t.heights)
    io = IOBuffer()
    count = 0
    function block(i,j,a,b,height,bottom)
        # Inclusive half-cell indices [i,a] and [j,b]. The centre of
        # the original tile remains at (0,0) with or without neighbours.
        count += 1
        x = (i+a-1-2rows)*_CELL/4
        y = (j+b-1-2cols)*_CELL/4
        w = (a-i+1)*_CELL/4
        d = (b-j+1)*_CELL/4
        z = (Float64(height)+bottom)/2
        h = (Float64(height)-bottom)/2
        print(io,"""<geom name="rpl_stone_$count" type="box" group="2" pos="$x $y $z" size="$w $d $h" solref="0.01 1" priority="1"/>""")
    end
    # The deepest floor forms a shared base. The same merging pass
    # covers shallower pit floors, stone tops and flat tile spacings.
    block(1,1,nx,ny,pit,pit-0.1)
    # Reserve each spawn platform before merging the narrower lanes. A
    # lane at z=0 can otherwise cut the platform lengthwise, leaving two
    # opposing side contacts that trap a penetrating sole between boxes.
    pitch = _TILE + round(Int,1/_CELL)
    platform = (1+_TILE-_PLATFORM):(_TILE+_PLATFORM-2)
    for start in 0:pitch:rows-_TILE
        minimum(view(t.heights,start+1:start+_TILE,:)) < -0.15f0 || continue
        x = platform .+ 2start
        deck = view(top,x,platform)
        all(iszero,deck) || continue
        block(first(x),first(platform),last(x),last(platform),0,pit)
        fill!(deck,pit)
    end
    # Coalesce coplanar runs to avoid placing a seam under the foot
    # at every sample. Mark consumed patches in the temporary grid only.
    for j in 1:ny, i in 1:nx
        height = top[i,j]
        height == pit && continue
        a,b = i,j
        while a<nx && top[a+1,j] == height
            a += 1
        end
        while b<ny && all(k -> top[k,b+1] == height,i:a)
            b += 1
        end
        top[i:a,j:b] .= pit
        block(i,j,a,b,height,pit)
    end
    return String(take!(io))
end
