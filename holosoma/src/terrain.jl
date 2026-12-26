# The three OBJ files are eight-corner cuboids in the mocap world. Their local
# x and y axes are not, in general, aligned with the world axes.
const BOX_HASHES = (
    "7c1c8eeaff597686370b3f7f8f787e788348f2beb495b0f4db5025defea94e60",
    "5742c6b272bafc1f299b38c339eb964d325c149879485a3f80f73cb2facbf8e1",
    "75cf8fa9c5a018b0d3bf45198f230777cd3ffcfe6be3214993ffbae04dd6cdbd")
const CLIMB_SCALE = 1.32/1.78

"""Oriented G1-sized box colliders for the pinned mocap_climb_seq_0 assets."""
function climb_boxes(root=get(ENV,"HOLOSOMA_ROOT",DEFAULT_ROOT))
    dir = joinpath(root,"src/holosoma_retargeting/holosoma_retargeting/demo_data/climb",
                   "mocap_climb_seq_0","box_models")
    map(1:3) do i
        name = "box$i"
        data = read(joinpath(dir,"$name.obj"))
        bytes2hex(sha256(data)) == BOX_HASHES[i] || error("unexpected $name geometry")
        v = [parse.(Float64,split(l)[2:4]) .* CLIMB_SCALE
             for l in split(String(data),'\n') if startswith(l,"v ")]
        dx,dy,dz = v[5]-v[1], v[3]-v[1], v[2]-v[1]
        center = (v[1]+v[8])/2
        half = norm.([dx,dy,dz])/2
        (;name,center,half,yaw=atan(dx[2],dx[1]))
    end
end

function _obstacles(root,robot,terrain)
    terrain === :flat && return ""
    terrain === :climb && robot === :g1 || throw(ArgumentError("expected :flat or G1 :climb"))
    join(["""<geom type="box" name="$(b.name)" pos="$(join(b.center,' '))" size="$(join(b.half,' '))"
             quat="$(cos(b.yaw/2)) 0 0 $(sin(b.yaw/2))" group="2"/>"""
          for b in climb_boxes(root)],"\n")
end

"""Standing reset location (x, y, yaw) shared by the flat and climbing trials."""
function climb_start(root=get(ENV,"HOLOSOMA_ROOT",DEFAULT_ROOT))
    first = Float64.(load_climb(root)[:,:,1]) .* CLIMB_SCALE
    hips = first[:,44] - first[:,48]
    (first[1,1],first[2,1],atan(-hips[1],hips[2]))
end
