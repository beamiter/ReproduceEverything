# Julia adaptation of SuperVisualMimic terrain/features.py and terrain/boxes.py.
# Copyright 2026 The SuperVisualMimic Authors. Licensed under Apache-2.0.

struct _ProbePoint
    body::Int
    center::SVector{3,Float64}
    radius::Float64
end

"""
    TerrainProbe(sim; reach=0.25)

Collect the G1's collision spheres and capsule ends in body coordinates for
the world model. On each body, nearby centers merge using the larger radius.
The resulting probe can be reused across resets and box layouts.
"""
struct TerrainProbe
    points::Vector{_ProbePoint}
    root::Int
    reach::Float64
    num_points::Int
    dim::Int
end

function _add_probe!(points, body, center, radius)
    for (i, p) in pairs(points)
        if p.body == body && norm(p.center - center) < 0.03
            points[i] = _ProbePoint(body, p.center, max(radius, p.radius))
            return
        end
    end
    push!(points, _ProbePoint(body, center, radius))
    return
end

function TerrainProbe(s::Simulator; reach=0.25)
    _checkopen(s)
    isfinite(reach) && reach > 0 || throw(ArgumentError("probe reach must be positive and finite"))
    points = _ProbePoint[]
    # mjModel offsets from the same pinned MuJoCo 3.16.0 headers as simulator.jl.
    # All bodies except the camera body were fitted with visual capsules.
    bodies = Set{Int}(s.meta.capsules.bodies)
    push!(bodies, s.meta.camera.body)
    GC.@preserve s begin
        n = _size(s, _MODEL.ngeom)
        kind = _buffer(s.model, 2416, n, Cint)
        contact = _buffer(s.model, 2424, n, Cint)
        body_id = _buffer(s.model, 2448, n, Cint)
        sizes = _buffer(s.model, _MODEL.geom_size, (3, n))
        pos = _buffer(s.model, 2552, (3, n))
        quat = _buffer(s.model, 2560, (4, n))
        for g in 1:n
            body_id[g] in bodies && contact[g] != 0 || continue
            b = Int(body_id[g]) + 1
            p = SVector{3,Float64}(view(pos, :, g))
            radius = sizes[1,g]
            if kind[g] == 2  # mjGEOM_SPHERE
                _add_probe!(points, b, p, radius)
            elseif kind[g] == 3  # mjGEOM_CAPSULE
                # The capsule lies along the geom's local z axis.
                w, x, y, z = view(quat, :, g)
                axis = sizes[2,g] * SVector(2*(x*z + w*y), 2*(y*z - w*x), w*w + z*z - x*x - y*y)
                _add_probe!(points, b, p + axis, radius)
                _add_probe!(points, b, p - axis, radius)
            else
                throw(ArgumentError("unsupported robot collision geom type $(kind[g])"))
            end
        end
    end
    npoints = length(points)
    TerrainProbe(points, s.meta.root_body + 1, reach, npoints, 4 * npoints)
end

# Signed distance and outward normal of the nearest box surface or the ground.
# Ties go to the first box, even when its face coincides with the ground.
function _probe_surface(point, boxes, ::Val{diff}=Val(false)) where {diff}
    best = Inf
    zero3 = zero(SMatrix{3,3,Float64,9})
    hessian = zero3
    normal = SVector(0.0, 0.0, 1.0)
    for box in boxes
        c, s = box[4]^2 - box[7]^2, 2 * box[4] * box[7]
        x, y = point[1] - box[1], point[2] - box[2]
        offset = SVector(c*x + s*y, c*y - s*x, point[3] - box[3])
        q = abs.(offset) - 0.5 * SVector(box[8], box[9], box[10])
        outside = max.(q, 0.0)
        d = norm(outside)
        dist = d + min(0.0, maximum(q))
        dist < best || continue
        best = dist
        if d > 0
            direction = outside / max(d, 1e-9)
        else
            # Within a box, use the axis of the closest face (x first on ties).
            k = argmax(q)
            direction = SVector{3,Float64}(k == 1, k == 2, k == 3)
        end
        nx, ny, nz = ifelse.(offset .>= 0, direction, -direction)
        normal = SVector(c*nx - s*ny, s*nx + c*ny, nz)
        if diff
            # The nearest face is locally planar. Near a corner or edge the
            # closest-point displacement changes direction as the point moves.
            hessian = zero3
            if d > 0
                rot = @SMatrix [c -s 0.0; s c 0.0; 0.0 0.0 1.0]
                active = Diagonal(Float64.(q .>= 0))
                projected = rot * active * transpose(rot)
                d >= 1e-9 && (projected -= normal * transpose(normal))
                hessian = projected / max(d, 1e-9)
            end
        end
    end
    if point[3] < best
        best, normal, hessian = point[3], SVector(0.0, 0.0, 1.0), zero3
    end
    diff ? (best, normal, hessian) : (best, normal)
end

function _probe_features(probe, xpos, xmat, boxes)
    result = Vector{Float32}(undef, probe.dim)
    _, root_rotation = _depth_pose(xpos, xmat, probe.root)
    for (i, point) in pairs(probe.points)
        pos, rotation = _depth_pose(xpos, xmat, point.body)
        dist, normal = _probe_surface(pos + rotation * point.center, boxes)
        clearance = clamp((dist - point.radius) / probe.reach, -1.0, 1.0)
        fade = clamp(1.0 - clearance, 0.0, 1.0)
        base = probe.num_points + 3 * (i - 1)
        result[i] = clearance
        result[base+1:base+3] .= fade * (transpose(root_rotation) * normal)
    end
    result
end

"""
    probe_features(probe, sim) -> Vector{Float32}

Read the world model's privileged terrain input at the current simulator pose.
The first P values are signed clearances divided by reach, clipped to [-1, 1].
They are followed by P consecutive root-frame normal triples, fading to zero
at the edge of the probe's reach.
"""
function probe_features(probe::TerrainProbe, s::Simulator)
    _checkopen(s)
    GC.@preserve s begin
        n = _size(s, _MODEL.nbody)
        _probe_features(probe, _buffer(s.data, _DATA.xpos, (3,n)),
                        _buffer(s.data, _DATA.xmat, (9,n)), s.boxes)
    end
end

include("probe_ad.jl")
