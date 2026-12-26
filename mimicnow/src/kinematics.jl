export tracked_bodies, tracking_reward, soft_termination

# Parent indices count pelvis as link 1. Every other moving link has one SDK joint.
const LINKS = let path = joinpath(@__DIR__,"..","data","links.txt")
    include_dependency(path)
    map(readlines(path)[2:end]) do line
        name,parent,rest... = split(line)
        a = parse.(Float64,rest)
        (; name=String(name), parent=parse(Int,parent), offset=SVector{3}(a[1:3]),
           rot=SMatrix{3,3}(_quatmat(a[4:7])), axis=SVector{3}(a[8:10]), lo=a[11], hi=a[12])
    end
end
const QMIN = [l.lo for l in LINKS]
const QMAX = [l.hi for l in LINKS]
const SOFT_LO = QMIN + .05*(QMAX-QMIN)
const SOFT_HI = QMAX - .05*(QMAX-QMIN)
# Pelvis, left/right hip roll, knee and ankle roll, torso, shoulder roll, elbow and wrist yaw.
const TRACKED = (1,3,5,7,9,11,13,16,18,20,23,25,27,30)
const Vec3 = SVector{3,Float64}
const Mat3 = SMatrix{3,3,Float64,9}

function _heading(R)
    x,y = R[1,1], R[2,1]
    n = sqrt(x^2+y^2+1e-9)
    c,s = x/n,y/n
    @SMatrix [c -s 0.; s c 0.; 0. 0. 1.]
end

function _skew(v)
    x,y,z = v
    @SMatrix [0. -z y; z 0. -x; -y x 0.]
end
function _so3exp(u)
    θ = norm(u)
    A = _skew(u)
    θ < 1e-7 && return I + A + .5*A*A
    I + (sin(θ)/θ)*A + ((1-cos(θ))/θ^2)*A*A
end
function _so3log(R)
    q = _quaternion(R)
    q[1] < 0 && (q = -q)
    x = q[2:4]
    n = norm(x)
    n < 1e-8 ? 2x : (2atan(n,q[1])/n)*x
end

"""Forward kinematics in the 14 tracked link frames, including link-origin velocities."""
function tracked_bodies(s)
    p,v,w = (Vector{Vec3}(undef,30) for _ in 1:3)
    R = Vector{Mat3}(undef,30)
    p[1],R[1],v[1],w[1] = s.p,s.R,s.v,s.w
    for (j,l) in enumerate(LINKS)
        i = l.parent
        d = R[i]*l.offset
        B = R[i]*l.rot
        p[j+1] = p[i]+d
        R[j+1] = B*_so3exp(l.axis*s.q[j])
        v[j+1] = v[i]+cross(w[i],d)
        w[j+1] = w[i]+(B*l.axis)*s.qd[j]
    end
    [(;p=p[i],R=R[i],v=v[i],w=w[i]) for i in TRACKED]
end

_angle2(A,B) = acos(clamp((dot(A,B)-1)/2,-1+1e-6,1-1e-6))^2

"""The analytic MimicNow MDP head. Use the post-step state and next reference frame."""
function tracking_reward(s,ref,a,prev)
    length(a) == length(prev) == 29 || throw(DimensionMismatch("expected 29 actions"))
    A = _heading(s.R*ref.R')
    anchor = Vec3(s.p[1],s.p[2],ref.p[3])
    rp = Vec3(ref.p)
    pos = ori = lv = av = 0.
    for (x,y) in zip(tracked_bodies(s),tracked_bodies(ref))
        pos += sum(abs2,anchor+A*(y.p-rp)-x.p)
        ori += _angle2(A*y.R,x.R)
        lv += sum(abs2,y.v-x.v)
        av += sum(abs2,y.w-x.w)
    end
    pos /= 14
    ori /= 14
    lv /= 14
    av /= 14
    root = sum(abs2,ref.p-s.p)
    track = exp(-pos/.3^2)+exp(-ori/.4^2)+exp(-lv)+exp(-av/3.14^2) +
            .5*exp(-root/.3^2)+.5*exp(-_angle2(ref.R,s.R)/.4^2)
    rate = sum(abs2,a-prev)
    limit = sum(max.(s.q.-SOFT_HI,0.) .+ max.(SOFT_LO.-s.q,0.))
    margin = termination_margin(s.p[3]-ref.p[3],s.R[3,3]-ref.R[3,3])
    (; reward=(track-.1rate-2limit)*DT, track=track/5, body_rmse=sqrt(pos), ori, lv, av,
       root, rate, limit, margin, failed=margin>1)
end

function soft_termination(s,ref)
    z = (abs(s.p[3]-ref.p[3])-.25)/.02
    t = (abs(s.R[3,3]-ref.R[3,3])-.8)/.04
    1 - inv((1+exp(z))*(1+exp(t)))
end
