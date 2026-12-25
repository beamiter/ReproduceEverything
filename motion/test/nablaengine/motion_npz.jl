# Optional integration test. PYTHON must point to a Python with NumPy.
# julia --project=motion motion/test/nablaengine/motion_npz.jl
module NativeMotionNPZTests

using Test, MotionControl, LinearAlgebra
const NE = NablaEngine
const SM = SuperMimic

const FIXTURES = raw"""
import sys
from pathlib import Path
import numpy as np

directory = Path(sys.argv[1])
def bodies(root):
    # The second body must never be mistaken for the root.
    return np.stack([root, np.full_like(root, 99)], axis=1)

p = np.array([[1,2,3], [4,5,6]])
q = np.array([[2,0,0,0], [0,0,0,-2]])
pos = np.array([[2,1], [4,3]])
vel = np.array([[6,5], [8,7]])
def save(name, dtype='S16', root='pelvis', names=('elbow','shoulder'), jp=pos, jv=vel):
    data = dict(fps=50, joint_pos=jp, joint_vel=jv, body_names=np.array([root,'arm'], dtype=dtype),
                body_pos_w=bodies(p), body_quat_w=bodies(q),
                body_lin_vel_w=bodies(p+10), body_ang_vel_w=bodies(p+20))
    if names is not None:
        data['joint_names'] = np.array(names, dtype=dtype)
    np.savez(directory / (name + '.npz'), **data)

save('bytes')
save('unicode', dtype='U16')
save('legacy', names=None)
save('wrong_root', root='arm')
save('duplicate', names=('elbow','elbow'))
save('extra_position', jp=np.c_[pos, p[:,0]])
save('extra_velocity', jv=np.c_[vel, p[:,0]])
save('extra_both', jp=p, jv=p)
"""

@testset "Native motion import with NumPy" begin
    tree = SM.DifferentiableSkeleton(parents=[0,1,2], joint_bodies=[2,3],
        body_positions=zeros(3,3), body_quaternions=[1 1 1; 0 0 0; 0 0 0; 0 0 0],
        joint_positions=zeros(3,2), joint_axes=[0 0; 1 1; 0 0])
    task = SM.GenCoordTask(2; dt=0.02f0, skeleton=tree)
    model = NE.Model(task; mass=ones(3), inertia=repeat(Matrix{Float64}(I,3,3),1,1,3),
                     joint_names=["shoulder","elbow"])
    env = NE.Env(model)
    python = get(ENV, "PYTHON", "python3")
    mktempdir() do dir
        run(`$python -c $FIXTURES $dir`)
        load(name; kwargs...) = SM.load_motion(joinpath(dir, name * ".npz"), env; python, kwargs...)
        clip = load("bytes")
        @test clip isa Matrix{Float32}
        @test size(clip) == (17,2)
        @test clip[1:7,:] == [1 4; 2 5; 3 6; 1 0; 0 0; 0 0; 0 -1]
        @test clip[8:9,:] == [1 3; 2 4]
        @test clip[10:15,:] == [11 14; 12 15; 13 16; 21 24; 22 25; 23 26]
        @test clip[16:17,:] == [5 7; 6 8]
        @test load("unicode") == clip
        @test load("legacy"; joint_order=["elbow","shoulder"]) == clip
        # Validate the raw matrices before reordering can drop surplus columns.
        redirect_stderr(devnull) do
            for name in ("legacy","wrong_root","duplicate","extra_position","extra_velocity","extra_both")
                @test_throws ProcessFailedException load(name)
            end
        end
    end
end

end
