# Independent endpoint projection and interpolation-fraction checks.
using LinearAlgebra, Random
include(joinpath(@__DIR__,"..","traj","traj_final.jl"))
using .JuliaFunTraj
include("motion_fixtures.jl")

# Construct impulse responses using differences of delayed powers. Solve
# the weighted projection using three multipliers in 256-bit arithmetic.
function reference_projection(h,s,g,raw)
    durations = BigFloat.(h)
    T = sum(durations)
    knots = [zero(BigFloat);cumsum(durations)]
    C = zeros(BigFloat,3,length(h))
    for k in eachindex(h), r in 1:3
        C[r,k] = ((T-knots[k])^r-(T-knots[k+1])^r)/factorial(r)
    end
    rhs = BigFloat[BigFloat(g.a)-s.a, BigFloat(g.v)-s.v-T*s.a,
                   BigFloat(g.p)-s.p-T*s.v-T^2*s.a/2]
    W = transpose(C) ./ durations
    λ = (C*W) \ (rhs-C*BigFloat.(raw))
    return BigFloat.(raw) + W*λ
end

function projection_audit(n,seed)
    rng = MersenneTwister(seed)
    worst = error = 0.
    for i in 1:n
        m = rand(rng,3:16)
        times = rand(rng,1:32,m)./16
        s, g = PVA(randn(rng,3)...), PVA(randn(rng,3)...)
        raw = randn(rng,m)
        b = JerkBasis(times)
        c = jerk_coordinates(b,reshape(raw,1,:))
        plan = jerk_plan(b,[s],[g],c)
        j = only(plan.trajectories).profile.jerks
        ref = reference_projection(times,s,g,raw)
        worst = max(worst,Float64(maximum(abs.(ref-j)./(1 .+ abs.(ref)))))
        z = first(measure(s,times,j))
        error=max(error,abs(z.p-g.p),abs(z.v-g.v),abs(z.a-g.a))
        @assert maximum(abs,jerk_coordinates(b,plan)-c;init=0.)<1e-10
    end
    println("projection seed=$seed n=$n max_relative_jerk_difference=$worst max_state_error=$error")
    @assert worst < 1e-10 && error<1e-9
end

# All states vary affinely in the interpolation fraction. At a given
# time, the upper limit permits at most (limit-reference)/difference.
# Both numerator and denominator are quadratics for velocity. The cubic
# derivative terms cancel, so the only interior candidates are roots of
# a quadratic. Inspect lower bounds by reflecting the quantities.
function velocity_bound(p0,p1,p2,q0,q1,q2,h)
    A = p2*q1 - p1*q2
    B = 2*(p2*q0 - p0*q2)
    C = p1*q0 - p0*q1
    d = B^2-4A*C
    x,y = if iszero(A)
        (iszero(B) ? Inf : -C/B, Inf)
    elseif d>=0
        ((-B-sqrt(d))/(2A),(-B+sqrt(d))/(2A))
    else
        (Inf,Inf)
    end
    best = 1.
    for t in (0.,h,x,y)
        0<=t<=h || continue
        q = q0+q1*t+q2*t^2
        if q>0
            best=min(best,(p0+p1*t+p2*t^2)/q)
        end
    end
    return best
end

function reference_fraction(s,ref,raw,lim)
    best=1.
    v,a=s.v,s.a
    dv=da=0.
    for (h,j,k) in zip(ref.times,ref.jerks,raw.jerks)
        dj=k-j
        for sign in (1.,-1.)
            vcap,acap,jcap = sign>0 ? (lim.v_max,lim.a_max,lim.j_max) :
                                       (-lim.v_min,-lim.a_min,-lim.j_min)
            sign*dj>0 && (best=min(best,(jcap-sign*j)/(sign*dj)))
            for time in (0.,h)
                q=sign*(da+dj*time)
                q>0 && (best=min(best,(acap-sign*(a+j*time))/q))
            end
            best=min(best,velocity_bound(vcap-sign*v,-sign*a,-sign*j/2,
                                         sign*dv,sign*da,sign*dj/2,h))
        end
        v+=a*h+j*h^2/2
        dv+=da*h+dj*h^2/2
        a+=j*h
        da+=dj*h
    end
    return best
end

function bounds_audit(n,seed)
    rng=MersenneTwister(seed)
    worst=0.
    changed=0
    for i in 1:n
        d,m=rand(rng,1:3),rand(rng,4:16)
        times=rand(rng,2:12,m)./16
        basis=JerkBasis(times)
        s=[PVA(randn(rng,3)...) for _ in 1:d]
        g=[PVA(randn(rng,3)...) for _ in 1:d]
        reference=.2 .* randn(rng,d,m-3)
        proposal=i%10==0 ? reference : 15 .* randn(rng,d,m-3)
        base=jerk_plan(basis,s,g,reference)
        raw=jerk_plan(basis,s,g,proposal)
        expected=1.
        limits=Limits{Float64}[]
        for k in 1:d
            r=base.trajectories[k].profile
            q=raw.trajectories[k].profile
            _,vmax,vmin,amax,amin=measure(s[k],times,r.jerks)
            slack=.02+rand(rng)
            v,a,j=ntuple(z->z==mod1(i,3) ? slack : 1e5,3)
            box=Limits(vmax+v,vmin-v,amax+a,amin-a,max(0.,maximum(r.jerks))+j,min(0.,minimum(r.jerks))-j)
            expected=min(expected,reference_fraction(s[k],r,q,box))
            push!(limits,box)
        end
        result=bounded_jerk_plan(basis,s,g,limits,proposal;reference,tol=0)
        changed += result.fraction<1
        worst=max(worst,abs(result.fraction-expected))
        @assert result.upper_fraction-result.fraction<1e-11
        @assert abs(result.fraction-expected)<1e-8 "case=$i expected=$expected fraction=$(result.fraction)"
        @assert all(within_limits(t,l) for (t,l) in zip(result.segment.trajectories,limits))
        target=reference+result.fraction*(proposal-reference)
        @assert maximum(abs,jerk_coordinates(basis,result.segment)-target)<1e-9
    end
    println("bounds seed=$seed n=$n clipped=$changed max_fraction_difference=$worst")
end

isempty(ARGS) || ARGS in (["--smoke"],["--stress"]) || error("use --smoke or --stress")
setprecision(BigFloat,256) do
    projection_audit(ARGS==["--stress"] ? 10000 : isempty(ARGS) ? 500 : 20,1859)
end
bounds_audit(ARGS==["--stress"] ? 50000 : isempty(ARGS) ? 1000 : 40,1860)
for n in (256,4096)
    b=JerkBasis(n,5.)
    println("phases=$n stored_bytes=",Base.summarysize(b))
end
