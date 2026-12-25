"""Independent MuJoCo reference for check_nabla_physics.jl.

Use the mjlab G1 XML and the drive armatures from its G1 motor parameters.
MuJoCo uses body angular components for free joints. All data exported here
instead uses world axes, as in SuperMimic. No controls, contact or limit loads
are included in M or qfrc_bias.
"""
import sys
import mujoco as mj
import numpy as np


def armature(name):
    if "wrist_pitch" in name or "wrist_yaw" in name:
        rotor, mid, output, g1, g2 = 0.068e-4, 0., 0., 5., 5.
    elif "hip_roll" in name or "knee" in name:
        rotor, mid, output, g1, g2 = 0.489e-4, 0.109e-4, 0.738e-4, 4.5, 5.
    elif "hip_pitch" in name or "hip_yaw" in name or "waist_yaw" in name:
        rotor, mid, output, g1, g2 = 0.489e-4, 0.098e-4, 0.533e-4, 4.5, 1 + 48/22
    else:
        rotor, mid, output, g1, g2 = 0.139e-4, 0.017e-4, 0.169e-4, 1 + 46/18, 1 + 56/16
    count = 2 if "ankle" in name or "waist_pitch" in name or "waist_roll" in name else 1
    return count * ((rotor * g1**2 + mid) * g2**2 + output)


def main(xml):
    m = mj.MjModel.from_xml_path(xml)
    assert (m.nbody, m.nq, m.nv) == (31,36,35)
    m.dof_armature[6:] = [armature(m.joint(i).name) for i in range(1,m.njnt)]
    rng = np.random.default_rng(258021)
    samples = 32
    d = mj.MjData(m)
    M = np.zeros((m.nv,m.nv))
    J = np.zeros((3,m.nv))
    # The Julia parent reads this private byte stream in column-major order.
    # Send native Float64 arrays on the same host, with matrices transposed.
    def write(*arrays):
        for array in arrays:
            sys.stdout.buffer.write(np.ascontiguousarray(array, dtype=np.float64).tobytes())

    write(samples, m.dof_armature[6:])
    for b in range(samples):
        if b == 0:
            d.qpos[:] = m.qpos0
            velocity = np.zeros(m.nv)
        else:
            d.qpos[:3] = rng.normal(size=3)
            q = rng.normal(size=4)
            d.qpos[3:7] = q / np.linalg.norm(q)
            d.qpos[7:] = rng.uniform(*m.jnt_range[1:].T)
            velocity = rng.normal(scale=2., size=m.nv)
        R = np.zeros(9)
        mj.mju_quat2Mat(R, d.qpos[3:7].copy())
        H = np.eye(m.nv)
        H[3:6,3:6] = R.reshape(3,3).T
        d.qvel[:] = H @ velocity
        mj.mj_forward(m,d)
        mj.mj_fullM(m,M,d.qM)
        # d/dt(R^T) omega_world = -R^T (omega_world x omega_world) = 0.
        write(d.qpos, velocity, (H.T @ M @ H).T, H.T @ d.qfrc_bias)
        for body in range(1,m.nbody):
            local = rng.normal(scale=.1, size=3)
            position = d.xpos[body] + d.xmat[body].reshape(3,3) @ local
            mj.mj_jac(m,d,J,None,position,body)
            write(local, position, (J @ H).T)


if __name__ == "__main__":
    main(sys.argv[1])
