# CPU geometry for the FAR RPL FALCON distillation preset (amazon-far/RPL
# 1ca0250, config_values/{terrain,camera,observation}.py). Tile generation
# and projection follow Holosoma 91647ee, terrain_utils.py and warp_depth.py.
import StaticArrays

const _Point3 = StaticArrays.SVector{3,Float64}
const _Rot3 = StaticArrays.SMatrix{3,3,Float64,9}
const _CELL = 0.05
const _TILE = 160
const _ZSTEP = 0.005
const _PLATFORM = 40

"""
One 8 m × 8 m FALCON tile. Coordinates are local to its centre, including
elevation. Use `:slopes` for a random direction or `:slope_up` and
`:slope_down` to fix the direction for a slope expert. The teacher samples
the raw field, while the cameras see its triangle mesh, including steep
faces. For stepping stones, `neighbors=true` includes the two neighboring
difficulty rows along x, separated by 1 m of level ground. Treat both
arrays as read-only.
"""
struct Terrain
    kind::Symbol
    difficulty::Float32
    heights::Matrix{Float32}
    vertices::Matrix{_Point3}
end

function _slope!(rng, z, difficulty, roughness, kind)
    # Pyramid truncated at the elevation of a 2 m platform corner.
    amplitude = trunc(Int,(0.01+0.04rand(rng))/_ZSTEP)
    sign = kind === :slopes ? rand(rng,(-1,1)) : kind === :slope_up ? -1 : 1
    peak = trunc(Int,0.75*difficulty*_CELL/_ZSTEP*_TILE/2) * sign
    mid = _TILE÷2
    fraction(i) = (mid-abs(mid-i))/mid
    limit = trunc(Int,peak*fraction(mid-_PLATFORM÷2)^2)
    # Bilinear interpolation from the 0.2 m roughness grid, with both
    # endpoints included in both grids, then round to vertical units.
    grid = rand(rng,-amplitude:amplitude,40,40)
    for j in 0:_TILE-1, i in 0:_TILE-1
        value = clamp(trunc(Int,peak*fraction(i)*fraction(j)),min(0,limit),max(0,limit))
        if roughness
            x, y = i*39/(_TILE-1), j*39/(_TILE-1)
            a, b = min(floor(Int,x),38), min(floor(Int,y),38)
            u, v = x-a, y-b
            lo = (1-u)*grid[a+1,b+1]+u*grid[a+2,b+1]
            hi = (1-u)*grid[a+1,b+2]+u*grid[a+2,b+2]
            value += round(Int,(1-v)*lo+v*hi)
        end
        z[i+1,j+1] = value
    end
end

function _stairs!(rng,z,difficulty,kind)
    width = trunc(Int,(0.25+0.05rand(rng))/_CELL)
    # In Holosoma the up tile has a low centre. Ascending means travelling
    # outward from spawn. The random riser perturbation is in integer cells.
    rise = trunc(Int,(0.01+0.25difficulty)/_ZSTEP) * (kind === :stairs_up ? -1 : 1)
    level = 0
    for border in width:width:(_TILE-_PLATFORM)÷2
        level += rise+rand(rng,-2:6)
        z[border+1:end-border,border+1:end-border] .= level
    end
end

function _stones!(rng,z,difficulty)
    width = trunc(Int,(0.40+difficulty*(0.25-0.40))/_CELL)
    rowgap = trunc(Int,(0.025+difficulty*(0.075-0.025))/_CELL)
    colgap = trunc(Int,(0.05+difficulty*(0.70-0.05))/_CELL)
    high = trunc(Int,0.05rand(rng)/_ZSTEP)
    fill!(z,trunc(Int,-(0.4+2.1rand(rng))/_ZSTEP))
    # Holosoma draws two rows then two columns. The column origin uses
    # the column gap even though the lateral stride uses the row gap.
    for axis in 1:2
        offset = (_TILE-2width-(axis==1 ? rowgap : colgap))÷2
        tile = axis==1 ? z : transpose(z)
        for lane in 0:1, i in 0:width+colgap:_TILE-1
            j = offset+lane*(width+rowgap)
            tile[i+1:min(i+width,_TILE),j+1:j+width] .= rand(rng,(-high-1):(high-1))
        end
    end
    middle = (_TILE-_PLATFORM)÷2+1:(_TILE+_PLATFORM)÷2
    z[middle,middle] .= 0
end

# Snap the lower vertex toward an adjacent high vertex for rises steeper
# than 0.75 m/m, creating vertical risers and stone sides in the mesh.
function _terrain_vertices(z,heights)
    vertices = Matrix{_Point3}(undef,size(z))
    nx,ny = size(z)
    for j in axes(z,2), i in axes(z,1)
        tall(a,b) = 1 <= a <= nx && 1 <= b <= ny && z[a,b]-z[i,j] > 7.5
        dx = tall(i+1,j)-tall(i-1,j)
        dy = tall(i,j+1)-tall(i,j-1)
        diagonal = tall(i+1,j+1)-tall(i-1,j-1)
        x = (i-1-nx÷2 + (dx==0 ? diagonal : dx))*_CELL
        y = (j-1-ny÷2 + (dy==0 ? diagonal : dy))*_CELL
        vertices[i,j] = _Point3(x,y,heights[i,j])
    end
    return vertices
end

# The upstream FALCON terrain uses 8 m rows, 1 m spacing and a level
# border outside rows 0:9. Keep the local column along the commanded x
# axis. Generate adjacent tiles without advancing the episode's RNG.
function _stone_strip(center,difficulty,course_seed)
    pitch = _TILE + round(Int,1/_CELL)
    strip = zeros(Int,_TILE+2pitch,_TILE)
    strip[pitch+1:pitch+_TILE,:] .= center
    # With fixed difficulty, key the adjacent pair to the centre geometry.
    # In a curriculum each row is the actual tile visited on level change.
    side_rng = isnothing(course_seed) ? Xoshiro(reinterpret(UInt64,
        SHA.sha256(reinterpret(UInt8,vec(center))))[1]) : nothing
    for side in (-1,1)
        level = round(Int,10difficulty) + side
        d = isnothing(course_seed) ? round(difficulty + side/10;digits=12) : level/10
        0 <= d <= 0.9 || continue
        rng = isnothing(course_seed) ? side_rng : Xoshiro(course_seed+UInt64(level))
        start = (1+side)*pitch
        _stones!(rng,view(strip,start+1:start+_TILE,:),d)
    end
    return strip
end

function Terrain(kind::Symbol; difficulty=0.3, rng=Random.default_rng(), roughness=true,
                 neighbors::Bool=false,course_seed=nothing)
    neighbors && kind !== :stepping_stones_columns &&
        throw(ArgumentError("neighbor rows are supported for stepping stones only"))
    0 <= difficulty <= 1 || throw(ArgumentError("terrain difficulty must be in [0,1]"))
    d = Float64(difficulty)
    z = zeros(Int,_TILE,_TILE)
    if kind in (:slopes,:slope_up,:slope_down)
        _slope!(rng,z,d,roughness,kind)
    elseif kind in (:stairs_up,:stairs_down)
        _stairs!(rng,z,d,kind)
    elseif kind === :stepping_stones_columns
        _stones!(rng,z,d)
    else
        throw(ArgumentError("unsupported terrain $kind"))
    end
    z .-= z[1+_TILE÷2,1+_TILE÷2]
    neighbors && (z = _stone_strip(z,d,course_seed))
    heights = Float32.(z .* _ZSTEP)
    return Terrain(kind,d,heights,_terrain_vertices(z,heights))
end

# Keep the same rounding on the centre tile regardless of map extent.
@inline function _gridpoint(x,n=_TILE)
    offset = (n-_TILE)÷2
    return 1+offset+floor(Int,clamp((Float64(x)+4)/_CELL,-offset,n-2-offset))
end

"""Raw heightfield sample in metres, with coordinates clamped to the tile."""
ground_height(t::Terrain,x,y) = t.heights[_gridpoint(x,size(t.heights,1)),_gridpoint(y)]

"""
    height_scan(terrain, root_position, yaw; offset=0, noise=0, rng=...)

Teacher's 16×10 grid, x-major with y changing fastest. The yaw is in
radians. A nonzero offset is a radius in grid cells for FALCON's five-point
minimum. Noise is a uniform half-width in metres, added after clipping.
Pass `noise=true` to use a 1 cm half-width.
"""
function height_scan(t::Terrain, position, yaw; offset::Integer=0, noise=0, rng=Random.default_rng())
    length(position)==3 && all(isfinite,position) && isfinite(yaw) ||
        throw(ArgumentError("expected finite XYZ and yaw"))
    0 <= offset < _TILE && isfinite(noise) && noise >= 0 || throw(ArgumentError("invalid height scan options"))
    result = _scan_heights(t,position,yaw,offset)
    width = noise === true ? 0.01 : noise
    for i in eachindex(result)
        value = clamp(Float32(position[3])-0.7f0-result[i],-0.5f0,0.5f0)
        result[i] = iszero(width) ? value : value+width*(2rand(rng)-1)
    end
    return result
end

function _scan_heights(t,position,yaw,offset)
    s,c = sincos(Float64(yaw))
    result = Vector{Float32}(undef,160)
    nx = size(t.heights,1)
    for (i,x) in enumerate(range(-0.8,0.8,length=16)), (j,y) in enumerate(range(-0.5,0.5,length=10))
        a = _gridpoint(position[1]+c*x-s*y,nx)
        b = _gridpoint(position[2]+s*x+c*y)
        h = t.heights[a,b]
        if offset > 0
            h = min(h,t.heights[max(1,a-offset),b],t.heights[min(nx,a+offset),b],
                t.heights[a,max(1,b-offset)],t.heights[a,min(_TILE,b+offset)])
        end
        result[10(i-1)+j] = h
    end
    return result
end

"""Mounts sampled once per episode. Call with randomize=true to perturb
each camera's local translation, Euler angles and horizontal FOV."""
struct DepthRig
    offsets::NTuple{2,_Point3}
    rotations::NTuple{2,_Rot3}
    fov::NTuple{2,Float64}
end

function _camera_rotation(roll,pitch,yaw)
    sx,cx = sincosd(roll)
    sy,cy = sincosd(pitch)
    sz,cz = sincosd(yaw)
    # Z-forward image coordinates (right, down, forward) in the torso
    # frame (forward, left, up), followed by local roll, pitch and yaw.
    basis = _Rot3(0,-1,0, 0,0,-1, 1,0,0)
    rx = _Rot3(1,0,0, 0,cx,sx, 0,-sx,cx)
    ry = _Rot3(cy,0,-sy, 0,1,0, sy,0,cy)
    rz = _Rot3(cz,sz,0, -sz,cz,0, 0,0,1)
    return rz*ry*rx*basis
end

function DepthRig(; randomize::Bool=false, rng=Random.default_rng())
    delta(scale) = randomize ? (2rand(rng)-1)*scale : 0.0
    nominal = (_Point3(0.135,0.06,0.02),_Point3(-0.125,-0.06,0.02))
    offsets = ntuple(i -> nominal[i]+_Point3(ntuple(_->delta(0.025),3)),2)
    rotations = ntuple(i -> _camera_rotation(delta(2.5),75.0+delta(3.0),180.0*(i-1)+delta(2.5)),2)
    return DepthRig(offsets,rotations,ntuple(_ -> 101.41+delta(5.0),2))
end

# For each terrain triangle, restrict ray tests to its projected bounds.
# At an integer pixel the screen-space barycentrics interpolate inverse
# depth, giving the intersection of the corresponding pinhole ray with that
# plane. Retain the nearest positive intersection, including back faces.
@inline function _project(v,f,cx,cy)
    invz = inv(v[3])
    return _Point3(cx+f*v[1]*invz,cy+f*v[2]*invz,invz)
end

function _raster_depth!(image,a,b,c)
    x0 = max(0,ceil(Int,min(a[1],b[1],c[1])))
    x1 = min(size(image,1)-1,floor(Int,max(a[1],b[1],c[1])))
    x0 <= x1 || return
    y0 = max(0,ceil(Int,min(a[2],b[2],c[2])))
    y1 = min(size(image,2)-1,floor(Int,max(a[2],b[2],c[2])))
    y0 <= y1 || return
    ab,ac = b-a,c-a
    det = ab[1]*ac[2]-ab[2]*ac[1]
    abs(det) > 1e-12 || return
    d = inv(det)
    @inbounds for y in y0:y1, x in x0:x1
        u = ((x-a[1])*ac[2]-(y-a[2])*ac[1])*d
        v = (ab[1]*(y-a[2])-ab[2]*(x-a[1]))*d
        if u >= -1e-10 && v >= -1e-10 && u+v <= 1+1e-10
            invz = a[3]+u*ab[3]+v*ac[3]
            invz > 0 && (image[x+1,y+1] = min(image[x+1,y+1],inv(invz)))
        end
    end
    return
end

const _FRONT = 1e-5
function _clip_triangle!(image,a,b,c,f,cx,cy)
    # Clip a triangle straddling the camera plane before projection. The
    # sensor's near limit is applied later so close obstacles still occlude.
    polygon = _Point3[]
    previous = c
    for p in (a,b,c)
        if (p[3] >= _FRONT) != (previous[3] >= _FRONT)
            u = (_FRONT-previous[3])/(p[3]-previous[3])
            push!(polygon,_project(previous+u*(p-previous),f,cx,cy))
        end
        p[3] >= _FRONT && push!(polygon,_project(p,f,cx,cy))
        previous = p
    end
    for i in 2:length(polygon)-1
        _raster_depth!(image,polygon[1],polygon[i],polygon[i+1])
    end
end

function _render_camera!(image,vertices,origin,rotation,fov,fast)
    stride = fast ? 5 : 1
    # Fast mode traces the central ray of each 5×5 block in the full sensor.
    cx,cy = (120-(stride-1)/2)/stride, (67.5-(stride-1)/2)/stride
    f = 120 / tand(fov/2) / stride
    # Cull distant rows of a long strip before allocating camera buffers.
    # Bound a corner ray at the far plane and include two extra cells
    # for triangles crossing the cut and vertices snapped to steep edges.
    width,ny = size(vertices)
    reach = 2.55*sqrt(1+(120^2+68^2)/(stride*f)^2)
    first_x = max(1,_gridpoint(origin[1]-reach,width)-2)
    last_x = min(width,_gridpoint(origin[1]+reach,width)+3)
    nx = last_x-first_x+1
    camera = Matrix{_Point3}(undef,nx,ny)
    projected = similar(camera)
    @inbounds for j in 1:ny, i in 1:nx
        p = transpose(rotation)*(vertices[first_x+i-1,j]-origin)
        camera[i,j] = p
        if p[3] >= _FRONT
            projected[i,j] = _project(p,f,cx,cy)
        end
    end
    @inbounds for j in 1:ny-1, i in 1:nx-1
        v = i+nx*(j-1)
        for (a,b,c) in ((v,v+nx+1,v+nx),(v,v+1,v+nx+1))
            z1,z2,z3 = camera[a][3],camera[b][3],camera[c][3]
            min(z1,z2,z3) > 2.55 && continue
            if min(z1,z2,z3) >= _FRONT
                _raster_depth!(image,projected[a],projected[b],projected[c])
            elseif max(z1,z2,z3) >= _FRONT
                _clip_triangle!(image,camera[a],camera[b],camera[c],f,cx,cy)
            end
        end
    end
    # Warp uses the ray through (120,67) as the depth axis even though
    # the intrinsics put the principal point at (120,67.5).
    q = -0.5/(stride*f)
    for j in axes(image,2)
        scale = (1+q*(j-1-cy)/f)/sqrt(1+q^2)
        @inbounds for i in axes(image,1)
            depth = image[i,j]*scale
            image[i,j] = depth <= 2.5 ? depth : 1000f0
        end
    end
end

# Antialiased bicubic shrink (align_corners=false). For 5:1 downsampling
# the cubic filter radius expands to ten input pixels on each axis.
function _depth_filter(n)
    weights = zeros(Float32,n,5n)
    for i in 1:n
        center = 5i-2
        for j in max(1,center-9):min(5n,center+9)
            d = abs(j-center)/5
            weights[i,j] = d <= 1 ? 1+d^2*(1.5d-2.5) : 2+d*(-4+d*(2.5-0.5d))
        end
        weights[i,:] ./= sum(view(weights,i,:))
    end
    return weights
end

const _DEPTH_X = _depth_filter(48)
const _DEPTH_Y = _depth_filter(27)

function _depth_resize(images)
    out = Array{Float32}(undef,48,27,2)
    for k in 1:2
        out[:,:,k] .= _DEPTH_X * view(images,:,:,k) * transpose(_DEPTH_Y)
    end
    return out
end

function _occlude!(rng,images,kind,mode)
    if mode === true
        p = rand(rng)
        cutoff = kind === :stepping_stones_columns ? 0.70 : 0.40
        mode = p < 0.10 ? :none : p < cutoff ? :small : :large
    end
    (mode === :none || mode === false) && return
    mode in (:small,:large) || throw(ArgumentError("expected :none, :small, :large or a boolean"))
    scale = size(images,1)÷48
    left,right = mode === :large ? (18scale,10scale) : (12scale,4scale)
    for j in axes(images,2), i in axes(images,1)
        if i <= left || i > size(images,1)-right
            value = 0.1f0+1.9f0*rand(rng,Float32)
            images[i,j,1] = images[i,j,2] = value
        end
    end
end

"""
    depth_pair(t, torso_position, torso_rotation; rig=DepthRig(), fast=false,
               noise=false, occlusion=false, rng=Random.default_rng())

Project terrain into front and back cameras at the given torso-to-world
pose. Return a 48×27×2 Float32 array (width, height, camera) in metres.
By default, cast at 240×135 and clip to [0.1,2] before the antialiased
resize, which can slightly overshoot. Fast mode omits the resize.
Optional noise includes 5% dropout. Occlusion can be randomized (true)
or fixed (:small, :large). Robot meshes are not part of this terrain pass.
"""
function depth_pair(t::Terrain, position, rotation; rig=DepthRig(), fast::Bool=false,
                    noise::Bool=false, occlusion=false, rng=Random.default_rng())
    length(position)==3 && size(rotation)==(3,3) || throw(DimensionMismatch("expected XYZ and a 3×3 rotation"))
    pos,rot = _Point3(position),_Rot3(rotation)
    all(isfinite,pos) && isapprox(transpose(rot)*rot,I;atol=1e-4) && det(rot)>0 ||
        throw(ArgumentError("invalid torso pose"))
    images = fill(1000f0,fast ? 48 : 240,fast ? 27 : 135,2)
    for k in 1:2
        _render_camera!(view(images,:,:,k),t.vertices,pos+rot*rig.offsets[k],rot*rig.rotations[k],rig.fov[k],fast)
    end
    if noise
        for i in eachindex(images)
            images[i] = rand(rng) < 0.05 ? -2.5f0 : images[i]*(1f0+0.1f0*randn(rng,Float32))
        end
    end
    _occlude!(rng,images,t.kind,occlusion)
    clamp!(images,0.1f0,2f0)
    return fast ? images : _depth_resize(images)
end

"""Four-frame metric ring buffer. Feed one captured pair per 10 Hz tick."""
mutable struct DepthDelay
    const frames::Array{Float32,4}
    const delay::Int
    cursor::Int
    function DepthDelay(; delay::Integer=2)
        0 <= delay < 4 || throw(ArgumentError("depth delay must be 0 to 3 captures"))
        new(fill(1.05f0,48,27,2,4),delay,0)
    end
end

function reset_depth!(buffer::DepthDelay)
    fill!(buffer.frames,1.05f0)
    buffer.cursor = 0
    return buffer
end

function delay_depth!(buffer::DepthDelay,frame)
    size(frame)==(48,27,2) || throw(DimensionMismatch("expected a 48×27×2 depth pair"))
    all(isfinite,frame) || throw(ArgumentError("nonfinite depth frame"))
    buffer.cursor = mod1(buffer.cursor+1,4)
    buffer.frames[:,:,:,buffer.cursor] .= frame
    return buffer.frames[:,:,:,mod1(buffer.cursor-buffer.delay,4)]
end
