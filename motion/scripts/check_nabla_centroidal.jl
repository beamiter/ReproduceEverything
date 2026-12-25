#!/usr/bin/env julia
# julia --project=motion motion/scripts/check_nabla_centroidal.jl G1.xml
# This independent reference check requires PYTHON with mujoco and numpy,
# plus the XML's mesh assets. The Julia engine does not need them.
module CheckNablaCentroidal

using MotionControl, JSON3, SHA

# Compare against MuJoCo's subtree routines, independent of the mass-matrix
# algorithm in Julia. Hinge armature only affects the joint-joint block and
# does not contribute to either engine's rigid-body momenta.
const REFERENCE = raw"""
import json, sys
import mujoco as mj
import numpy as np

xml, seed, samples = sys.argv[1:]
m = mj.MjModel.from_xml_path(xml)
if (m.nbody, m.nq, m.nv, m.body(1).name) != (31, 36, 35, "pelvis"):
    raise ValueError("expected a 29-DOF mjlab G1 with one free pelvis")
d = mj.MjData(m)
rng = np.random.default_rng(int(seed))
mass = m.body_subtreemass[1]
rows = []
for i in range(int(samples)):
    if i:
        d.qpos[:3] = rng.normal(size=3)
        q = rng.normal(size=4)
        d.qpos[3:7] = q / np.linalg.norm(q)
        d.qpos[7:] = rng.uniform(*m.jnt_range[1:].T)
        d.qvel[:] = rng.normal(scale=2, size=m.nv)
    mj.mj_forward(m, d)
    mj.mj_subtreeVel(m, d)
    J = np.empty((3, m.nv))
    H = np.empty_like(J)
    mj.mj_jacSubtreeCom(m, d, J, 1)
    mj.mj_angmomMat(m, d, H, 1)
    # MuJoCo uses body axes for free-joint angular velocity. Convert it
    # and the corresponding Jacobian columns to world axes for comparison.
    R = d.xmat[1].reshape(3, 3)
    v = d.qvel.copy()
    v[3:6] = R @ v[3:6]
    J[:, 3:6] = J[:, 3:6] @ R.T
    H[:, 3:6] = H[:, 3:6] @ R.T
    rows.append(dict(x=np.r_[d.qpos, v].tolist(), mass=mass,
        position=d.subtree_com[1].tolist(), velocity=d.subtree_linvel[1].tolist(),
        linear_momentum=(mass*d.subtree_linvel[1]).tolist(),
        angular_momentum=d.subtree_angmom[1].tolist(), jacobian=J.flatten("F").tolist(),
        momentum_matrix=np.vstack((mass*J, H)).flatten("F").tolist()))
print(json.dumps(dict(mujoco=mj.__version__, numpy=np.__version__, rows=rows)))
"""

# Body transforms are stored as Float32 in the SuperMimic skeleton. Compare
# every component in SI units and allow for this quantization.
const ATOL = (; mass=1e-12, position=1e-7, velocity=1e-6, jacobian=1e-7,
              linear_momentum=2e-5, angular_momentum=2e-5, momentum_matrix=5e-6)

function main(args)
    length(args) == 1 || error("usage: check_nabla_centroidal.jl G1.xml")
    xml = only(args)
    model = NablaEngine.load_g1(xml)
    seed, samples = 226, 32
    python = get(ENV,"PYTHON","python3")
    ref = JSON3.read(read(`$python -c $REFERENCE $xml $seed $samples`, String))
    length(ref.rows) == samples || error("incomplete MuJoCo reference")
    errors = Dict(k => 0.0 for k in keys(ATOL))
    for row in ref.rows
        result = NablaEngine.centroidal(model,Vector{Float64}(row.x))
        for k in keys(ATOL)
            a, b = getproperty(result,k), getproperty(row,k)
            delta = k == :mass ? abs(a-b) : maximum(abs,vec(a) - b)
            isfinite(delta) || error("nonfinite $k comparison")
            errors[k] = max(errors[k],delta)
        end
    end
    passed = all(k -> errors[k] <= ATOL[k],keys(ATOL))
    report = (; julia=string(VERSION), ref.mujoco, ref.numpy, xml_sha256=bytes2hex(open(sha256,xml)),
              seed, samples, joints=model.task.joints, mass_kg=sum(model.mass),
              max_absolute=errors, atol=ATOL, passed)
    JSON3.pretty(stdout,report)
    println()
    passed || error("G1 centroidal comparison failed")
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
