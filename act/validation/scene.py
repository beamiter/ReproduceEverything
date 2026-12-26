"""Export the fixed, compiled MuJoCo scene for the offline trajectory viewer."""
import base64
import json
from pathlib import Path
import zipfile

import mujoco as mj
import numpy as np


def encode(a):
    return base64.b64encode(a.tobytes()).decode()


def mesh(m, i):
    va, nv = m.mesh_vertadr[i], m.mesh_vertnum[i]
    fa, nf = m.mesh_faceadr[i], m.mesh_facenum[i]
    v = m.mesh_vert[va:va+nv]
    f = m.mesh_face[fa:fa+nf]
    assert f.min() >= 0 and f.max() < nv < 65536
    return dict(vertices=encode(v.astype("<f4")), triangles=encode(f.astype("<u2")))


def main():
    m = mj.MjModel.from_xml_path("assets/scene/bimanual_viperx_transfer_cube.xml")
    data = dict(meshes=[mesh(m,i) for i in range(m.nmesh)], bodies=[], geoms=[])
    for i in range(m.nbody):
        b = m.body(i)
        assert b.jntnum[0] <= 1
        j = m.joint(b.jntadr[0]) if b.jntnum[0] else None
        info = dict(parent=int(b.parentid[0]), pos=b.pos.tolist(), quat=b.quat.tolist(), name=b.name)
        if j is not None:
            assert not j.pos.any()
            info.update(kind=int(j.type[0]), axis=j.axis.tolist(), idx=int(j.qposadr[0]))
        data["bodies"].append(info)
    for i in range(m.ngeom):
        g = m.geom(i)
        assert g.type[0] == mj.mjtGeom.mjGEOM_MESH or g.name == "red_box", g.name
        data["geoms"].append(dict(name=g.name, body=int(g.bodyid[0]), pos=g.pos.tolist(),
                                  quat=g.quat.tolist(), mesh=int(g.dataid[0]), size=g.size.tolist()))
    # Reference positions for testing browser forward kinematics.
    d = mj.MjData(m)
    d.qpos[:16] = np.linspace(-0.35,0.35,16)
    mj.mj_forward(m,d)
    data["check"] = dict(q=d.qpos.tolist(),pos=d.geom_xpos.tolist(),rot=d.geom_xmat.tolist())
    data["license"] = Path("assets/gym-license/LICENSE").read_text()
    with zipfile.ZipFile("runs/scene.zip","w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("scene.json", json.dumps(data, separators=(",",":")))


if __name__ == "__main__":
    main()
