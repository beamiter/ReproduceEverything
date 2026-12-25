# Julia adaptation of SuperVisualMimic's terrain/depth.py and web_demo/src/depth.js.
# Copyright 2026 The SuperVisualMimic Authors. Licensed under Apache-2.0.
const _DepthVec3 = SVector{3,Float64}
const _DEPTH_MISS = 1.0e3

struct _DepthCapsule
    body::Int
    start::_DepthVec3
    stop::_DepthVec3
    radius::Float64
end

"""
    DepthCamera(meta)

Build unit pixel rays in the camera body's frame using the exported metadata.
Body IDs in the metadata are zero-based. The camera stores Julia column indices.
"""
struct DepthCamera
    body::Int
    pos::_DepthVec3
    height::Int
    width::Int
    near::Float64
    far::Float64
    rays::Vector{_DepthVec3}
    ray_cos::Vector{Float64}
    capsules::Vector{_DepthCapsule}
end

function DepthCamera(meta)
    cam = meta.camera
    h, w = Int(cam.height), Int(cam.width)
    fx, fy = cam.focal
    cx, cy = cam.center
    h > 0 && w > 0 && fx > 0 && fy > 0 || throw(ArgumentError("invalid camera intrinsics"))
    0 <= cam.near < cam.far || throw(ArgumentError("invalid camera depth range"))
    s, c = sincos(Float64(cam.pitch))
    rays = Vector{_DepthVec3}(undef, h * w)
    ray_cos = Vector{Float64}(undef, h * w)
    # Camera looks along +x, with +y left, +z up. Pixel centers have a half-pixel offset.
    for v in 1:h, u in 1:w
        i = (v - 1) * w + u
        y, z = (cx - u + 0.5) / fx, (cy - v + 0.5) / fy
        ray_cos[i] = inv(sqrt(1 + y*y + z*z))
        rays[i] = _DepthVec3(c + s*z, y, c*z - s) * ray_cos[i]
    end
    caps = _DepthCapsule[]
    spec = meta.capsules
    if !isnothing(spec)
        for i in eachindex(spec.bodies, spec.start, spec.end, spec.radius)
            push!(caps, _DepthCapsule(spec.bodies[i] + 1, _DepthVec3(spec.start[i]),
                                    _DepthVec3(spec.end[i]), spec.radius[i]))
        end
    end
    return DepthCamera(cam.body + 1, _DepthVec3(cam.pos), h, w, cam.near, cam.far,
                       rays, ray_cos, caps)
end

# MuJoCo gives the three *rows* of the body rotation consecutively.
function _depth_pose(xpos, xmat, body)
    p = _DepthVec3(view(xpos, :, body))
    R = transpose(SMatrix{3,3,Float64}(view(xmat, :, body)))
    return p, R
end

@inline function _depth_slab(o, d, half)
    scale = inv(abs(d) < 1e-9 ? 1e-9 : d)
    return minmax((-half - o) * scale, (half - o) * scale)
end

function _depth_box!(dist, rays, origin, box::SVector{10,Float64})
    # The official terrains only rotate around world z. Transform the ray into box space.
    x, y, z, qw, _, _, qz, sx, sy, sz = box
    c, s = qw*qw - qz*qz, 2*qw*qz
    rx, ry = origin[1] - x, origin[2] - y
    ox, oy, oz = c*rx + s*ry, c*ry - s*rx, origin[3] - z
    @inbounds for i in eachindex(dist, rays)
        dx, dy, dz = rays[i]
        x0, x1 = _depth_slab(ox, c*dx + s*dy, 0.5*sx)
        y0, y1 = _depth_slab(oy, c*dy - s*dx, 0.5*sy)
        z0, z1 = _depth_slab(oz, dz, 0.5*sz)
        enter = max(0.0, x0, y0, z0)
        if enter <= min(x1, y1, z1)
            dist[i] = min(dist[i], enter)
        end
    end
end

# Roots of t² + 2bt + c = 0. Starting inside the sphere counts as an immediate hit.
@inline function _depth_sphere(b, c)
    h = b*b - c
    h < 0 && return _DEPTH_MISS
    root = sqrt(h)
    return root >= b ? max(-b - root, 0.0) : _DEPTH_MISS
end

function _depth_capsule!(dist, rays, origin, start, stop, radius)
    axis, rel = stop - start, origin - start
    aa, ar, rr = dot(axis, axis), dot(axis, rel), dot(rel, rel)
    r2 = radius * radius
    # Reject rays missing the capsule's enclosing sphere before solving the cylinder.
    mid = rel - 0.5 * axis
    bound = dot(mid, mid) - (0.5 * sqrt(aa) + radius)^2
    @inbounds for i in eachindex(dist, rays)
        d = rays[i]
        bmid = dot(mid, d)
        bound > 0 && (bmid > 0 || bmid*bmid < bound) && continue
        ad, rd = dot(axis, d), dot(rel, d)
        a = aa - ad*ad
        b = aa*rd - ar*ad
        c = aa*rr - ar*ar - r2*aa
        h = b*b - a*c
        if h >= 0 && a > 1e-6 * aa
            t = (-b - sqrt(h)) / max(a, 1e-12)
            if 0 < t < dist[i] && 0 < ar + t*ad < aa
                dist[i] = t
            end
        end
        # Both end caps, also covering parallel rays and zero-length capsules.
        dist[i] = min(dist[i], _depth_sphere(rd, rr - r2),
                      _depth_sphere(rd - ad, rr - 2*ar + aa - r2))
    end
end

"""
    render_depth(camera, xpos, xmat, boxes; robot=true) -> Vector{Float32}

Render the clean depth image in policy order (row-major, top left first).
Pass MuJoCo body positions as 3×N, row-major rotations as 9×N and terrain
boxes as a collection of [x,y,z,qw,qx,qy,qz,sx,sy,sz] with yaw-only rotations.
Set `robot=false` to omit self-occlusion by the fitted body capsules.
"""
function render_depth(cam::DepthCamera, xpos, xmat, boxes; robot=true)
    size(xpos, 1) == 3 && size(xmat) == (9, size(xpos, 2)) ||
        throw(DimensionMismatch("expected 3×N xpos and 9×N xmat"))
    p, R = _depth_pose(xpos, xmat, cam.body)
    origin = p + R * cam.pos
    rays = similar(cam.rays)
    dist = similar(cam.ray_cos)
    for i in eachindex(rays)
        rays[i] = R * cam.rays[i]
        dz = rays[i][3]
        dist[i] = dz < -1e-6 ? max(-origin[3] / dz, 0.0) : _DEPTH_MISS
    end
    for box in boxes
        length(box) == 10 || throw(DimensionMismatch("expected box [x,y,z,qw,qx,qy,qz,sx,sy,sz]"))
        _depth_box!(dist, rays, origin, SVector{10,Float64}(box))
    end
    if robot
        for cap in cam.capsules
            pos, rot = _depth_pose(xpos, xmat, cap.body)
            _depth_capsule!(dist, rays, origin, pos + rot * cap.start, pos + rot * cap.stop, cap.radius)
        end
    end
    # The network sees optical-axis depth rather than Euclidean ray length.
    out = Vector{Float32}(undef, length(dist))
    for i in eachindex(out)
        depth = clamp(dist[i] * cam.ray_cos[i], cam.near, cam.far)
        out[i] = (depth - cam.near) / (cam.far - cam.near) - 0.5
    end
    return out
end
