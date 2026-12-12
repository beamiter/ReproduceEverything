# Independent continuous-distance checks. Line motion has a closed-form
# rational solution. For curved motion use 256-bit power polynomials,
# recursively partitioned by all roots of successive derivatives.
using Random
include(joinpath(@__DIR__,"..","traj","traj_final.jl"))
using .JuliaFunTraj

function motion(p,v,a,j,h,axis)
    times = isodd(axis) ? [h/4,zero(h),3h/4] : [h/2,h/2]
    jerks = isodd(axis) ? [j,zero(j),j] : [j,j]
    pr = Profile(times,jerks)
    return TrajectoryResult(pr,integrate_profile(PVA(p,v,a),pr),0,1,true)
end

function line_audit(n,seed)
    rng = MersenneTwister(seed)
    Q = Rational{BigInt}
    hits = 0
    for k in 1:n
        dim = rand(rng,1:5)
        h = rand(rng,(.25,.5,1.,2.))
        draw() = rand(rng,-16:16,dim)./8
        p,v,c,w = draw(),draw(),draw(),draw()
        sr = SyncResult([motion(p[i],v[i],0.,0.,h,i) for i in 1:dim],h)
        d,u = Q.(p-c),Q.(v-w)
        velocity2 = sum(abs2,u)
        closest = iszero(velocity2) ? Q(0) : clamp(-sum(d.*u)/velocity2,Q(0),Q(h))
        at(t) = sum(abs2,d+t*u)
        d2 = at(closest)
        threshold = Float64(sqrt(BigFloat(d2)))
        radius = (threshold,nextfloat(threshold),max(0.,prevfloat(threshold)),rand(rng))[mod1(k,4)]
        r2 = Q(radius)^2
        r = closest_approach(sr,c;velocity=w,radius)
        @assert Q(r.lower_bound)^2<=d2<=Q(r.distance)^2 && nextfloat(r.lower_bound)>=r.distance
        @assert r.time == Float64(closest)
        @assert r.intersects == (r2>=d2) == (r.first_contact !== nothing)
        if r.intersects
            hits+=1
            lo,hi = Q(r.first_contact.lower),Q(r.first_contact.upper)
            if at(Q(0))<=r2
                @assert lo==hi==0
            else
                @assert lo<=closest && at(lo)>=r2
                @assert hi>=closest || at(hi)<=r2
            end
        end
    end
    println("linear seed=$seed n=$n hits=$hits")
end

function root_between(f,lo,hi)
    sign = signbit(f(lo))
    for _ in 1:136
        mid = (lo+hi)/2
        value = f(mid)
        iszero(value) && return mid
        if signbit(value)==sign
            lo=mid
        else
            hi=mid
        end
    end
    return (lo+hi)/2
end

# Include derivative roots as candidates too, so an even-multiplicity
# zero is present even with no adjacent sign change.
function partition(coeff,h)
    while !isempty(coeff) && iszero(last(coeff))
        pop!(coeff)
    end
    length(coeff)<=1 && return BigFloat[0,h]
    cuts = partition([(i-1)*coeff[i] for i in 2:length(coeff)],h)
    out = copy(cuts)
    f(t) = evalpoly(t,coeff)
    for i in 2:length(cuts)
        lo,hi=cuts[i-1],cuts[i]
        f(lo)*f(hi)<0 && push!(out,root_between(f,lo,hi))
    end
    return unique!(sort!(out))
end

function cubic_reference(p,v,a,j,h,radius)
    rows = (BigFloat.(p),BigFloat.(v),BigFloat.(a)./2,BigFloat.(j)./6)
    d2 = zeros(BigFloat,7)
    for l in 1:4, r in 1:4
        d2[l+r-1] += sum(rows[l].*rows[r])
    end
    f(t) = evalpoly(t,d2)
    cuts = partition([(i-1)*d2[i] for i in 2:7],BigFloat(h))
    entry = nothing
    threshold = BigFloat(radius)^2
    for (i,t) in enumerate(cuts)
        gap = f(t)-threshold
        if gap<=big"1e-50"
            entry = i==1 || abs(gap)<=big"1e-50" ? t :
                    root_between(x->f(x)-threshold,cuts[i-1],t)
            break
        end
    end
    return sqrt(max(big"0.",minimum(f,cuts))), entry
end

function curve_audit(n,seed)
    rng = MersenneTwister(seed)
    hits = 0
    error = zero(BigFloat)
    for k in 1:n
        dim = rand(rng,1:4)
        h = rand(rng,(.25,.5,1.,2.,3.))
        scale = ldexp(1.,rand(rng,-850:850))
        draw() = rand(rng,-64:64,dim)./8
        p,v,a,j,c,w,b = (draw() for _ in 1:7)
        radius = rand(rng,0:64)/8
        sr = SyncResult([motion(scale*p[i],scale*v[i],scale*a[i],scale*j[i],h,i)
                         for i in 1:dim],h)
        r = closest_approach(sr,scale.*c;velocity=scale.*w,acceleration=scale.*b,radius=scale*radius)
        expected,entry = cubic_reference(p-c,v-w,a-b,j,h,radius)
        low,high = BigFloat(r.lower_bound)/scale,BigFloat(r.distance)/scale
        @assert low-big"1e-30"<=expected<=high+big"1e-30" "bounds k=$k $r $expected"
        @assert nextfloat(r.lower_bound)>=r.distance
        @assert r.intersects == (entry!==nothing) "contact k=$k $r $entry"
        if entry!==nothing
            hits+=1
            left,right = BigFloat(r.first_contact.lower),BigFloat(r.first_contact.upper)
            @assert left-big"1e-30"<=entry<=right+big"1e-30" "entry k=$k $r $entry"
            @assert right-left < 2e-15
        end
        error = max(error,abs(high-expected)/(1+expected))
        if k<=50
            coarse = closest_approach(sr,scale.*c;velocity=scale.*w,acceleration=scale.*b,
                                      radius=scale*radius,depth=0)
            @assert coarse.intersects==r.intersects && coarse.distance==r.distance
        end
    end
    println("cubic seed=$seed n=$n hits=$hits normalized_error=$(Float64(error))")
end

# Truncated-power representation of a pulse train. Every pulse contributes
# the difference of two delayed cubic ramps. This also covers the zero-jerk
# continuation beyond the last command of an independent axis.
function pulse_state(tr,t)
    s = first(tr.knots)
    x = BigFloat(t)
    p,v,a,j = s.p+x*(s.v+x*s.a/2),s.v+x*s.a,BigFloat(s.a),zero(x)
    start = zero(x)
    for (h,jerk) in zip(tr.profile.times,tr.profile.jerks)
        finish = start+h
        left,right = max(x-start,0),max(x-finish,0)
        p += jerk*(left^3-right^3)/6
        v += jerk*(left^2-right^2)/2
        a += jerk*(left-right)
        start<=x<finish && (j=BigFloat(jerk))
        start = finish
    end
    return p,v,a,j
end

function switch_audit(n,seed)
    rng = MersenneTwister(seed)
    hits = later = pieces = 0
    error = 0.
    for k in 1:n
        dim = rand(rng,2:4)
        draw() = rand(rng,-12:12,dim)./4
        center,speed,accel = draw(),draw(),draw()
        start = PVA.(draw(),draw(),draw())
        plan = SyncResult{Float64}[]
        radius = isodd(k) ? .25 : rand(rng,0:24)/4
        for segment in 1:2
            trajectories = TrajectoryResult{Float64}[]
            for i in 1:dim
                last_tick = isodd(i) ? 16 : rand(rng,8:16)
                cuts = sort([0,rand(rng,0:last_tick),rand(rng,0:last_tick),last_tick])
                pr = Profile(diff(cuts)./8,rand(rng,-3:3,3).*1.5)
                tr = TrajectoryResult(pr,integrate_profile(start[i],pr),0,1,true)
                start[i] = PVA(Float64.(pulse_state(tr,2.)[1:3])...)
                push!(trajectories,tr)
            end
            push!(plan,SyncResult(trajectories,2.))
        end
        if isodd(k)
            # Force a contact somewhere in the second segment. Earlier
            # encounters are allowed and must still be reported first.
            t = rand(rng,1:15)/8
            point = [Float64(first(pulse_state(x,t))) for x in plan[2].trajectories]
            center = point .- speed.*(2+t) .- accel.*((2+t)^2/2) .+ .0625
        end
        best,entry = BigFloat(Inf),nothing
        for (segment,sr) in enumerate(plan)
            times = vcat([0.,sr.duration],(cumsum(tr.profile.times) for tr in sr.trajectories)...)
            unique!(sort!(times))
            for i in 1:length(times)-1
                pieces += 1
                local_t = times[i]
                t = 2*(segment-1)+local_t
                states = [pulse_state(tr,local_t) for tr in sr.trajectories]
                p,v,a,j = ([s[q] for s in states] for q in 1:4)
                p .-= center .+ speed.*t .+ accel.*(t^2/2)
                v .-= speed .+ accel.*t
                a .-= accel
                distance,r = cubic_reference(p,v,a,j,times[i+1]-local_t,radius)
                best=min(best,distance)
                if entry===nothing && r!==nothing
                    entry = (segment,t+r)
                end
            end
        end
        actual = closest_approach(plan,center;velocity=speed,acceleration=accel,radius)
        @assert BigFloat(actual.lower_bound)-big"1e-28"<=best<=BigFloat(actual.distance)+big"1e-28"
        @assert actual.distance<=nextfloat(actual.lower_bound)
        @assert (entry!==nothing)==actual.intersects
        if entry!==nothing
            hits+=1
            later += entry[1]==2
            hit=actual.first_contact
            @assert hit.segment==entry[1] && BigFloat(hit.lower)-big"1e-28"<=entry[2]<=BigFloat(hit.upper)+big"1e-28"
        end
        error=max(error,abs(actual.distance-best)/(1+best))
    end
    println("switched seed=$seed plans=$n pieces=$pieces hits=$hits second_segment=$later normalized_error=$(Float64(error))")
end

isempty(ARGS) || ARGS in (["--smoke"],["--stress"]) || error("use --smoke or --stress")
setprecision(BigFloat,256) do
    line_audit(ARGS==["--stress"] ? 20000 : isempty(ARGS) ? 1000 : 40,5116)
    curve_audit(ARGS==["--stress"] ? 2000 : isempty(ARGS) ? 150 : 10,5117)
    switch_audit(ARGS==["--stress"] ? 400 : isempty(ARGS) ? 30 : 5,5118)
end
