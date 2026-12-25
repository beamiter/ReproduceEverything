# FALCON moves the lower vertices toward steep edges to form near-vertical
# stone walls. A MuJoCo heightfield instead interpolates a slope down to
# the pit. Its internal triangle seams also affect the 5 mm foot spheres.
# Construct collision boxes from the same height samples used by the scan.
function _stone_surfaces(z)
    nx,ny = size(z) .- 1
    pit = minimum(z)
    top = fill(pit,2nx,2ny)
    @inbounds for j in 1:ny, i in 1:nx
        a,b = z[i,j],z[i+1,j]
        c,d = z[i,j+1],z[i+1,j+1]
        # Only full high quads support feet. Never extend a stone into
        # a missing cell. At touching lanes with different elevations,
        # meet at the midpoint using each quarter's nearest vertex.
        min(a,b,c,d) == pit && continue
        top[2i-1,2j-1] = a
        top[2i,  2j-1] = b
        top[2i-1,2j  ] = c
        top[2i,  2j  ] = d
    end
    return top,pit
end

function _stone_geometry(t::Terrain)
    top,pit = _stone_surfaces(t.heights)
    nx,ny = size(top)
    io = IOBuffer()
    count = 0
    function block(i,j,a,b,height,bottom)
        # Inclusive half-cell indices [i,a] and [j,b]. The first
        # vertex lies at -4 m, the last at +3.95 m on both axes.
        count += 1
        x = (i+a-1-2*_TILE)*_CELL/4
        y = (j+b-1-2*_TILE)*_CELL/4
        w = (a-i+1)*_CELL/4
        d = (b-j+1)*_CELL/4
        z = (Float64(height)+bottom)/2
        h = (Float64(height)-bottom)/2
        print(io,"""<geom name="rpl_stone_$count" type="box" group="2" pos="$x $y $z" size="$w $d $h" solref="0.01 1" priority="1"/>""")
    end
    block(1,1,nx,ny,pit,pit-0.1)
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
