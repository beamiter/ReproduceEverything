# Independent oracle for benchmarks/astar_optimal.jl. Divide the time
# interval at a zero of the follower velocity and interpolate the margin
# from three absolute positions per piece. No relative-motion formulas.
function reference_clearance(::Type{T}, x, y, rule) where T
    t0, t1 = T(x.t), T(y.t)
    actor = rule.actor
    front = rule.side === :front
    pos(t) = T(actor.s0) + T(actor.v0)*t + T(actor.a)*t^2/2
    vel(t) = T(actor.v0) + T(actor.a)*t
    ev(t) = T(x.v) + T(y.a)*(t-t0)
    es(t) = T(x.s) + T(x.v)*(t-t0) + T(y.a)*(t-t0)^2/2
    follower(t) = front ? ev(t) : vel(t)
    function clearance(t, s=es(t), v=ev(t))
        gap = front ? pos(t)-s : s-pos(t)
        return gap - T(rule.gap) - T(rule.headway)*max(zero(T), front ? v : vel(t))
    end
    best = min((clearance(t0),t0), (clearance(t1,T(y.s),T(y.v)),t1), (clearance(t1),t1))
    v0, v1 = follower(t0), follower(t1)
    middle = v0*v1 < 0 ? (t0*v1-t1*v0)/(v1-v0) : t0
    for (left,right) in ((t0,middle), (middle,t1))
        left < right || continue
        a, b, c = clearance(left), clearance((left+right)/2), clearance(right)
        best = min(best, (a,left), (c,right))
        q = 2*(a+c-2b)
        p = c-a-q
        if q>0 && -2q<p<0
            t = left - p*(right-left)/(2q)
            best = min(best, (clearance(t),t))
        end
    end
    return best
end

function audit_clearance(n, seed)
    rng = MersenneTwister(seed)
    Q = Rational{BigInt}
    interior = hidden = reversals = feasible = 0
    largest_error = largest_time_error = 0.
    draw() = rand(rng,-96:96)/8
    for i in 1:n
        x = Node(draw(),draw(),draw(),draw(),0.)
        dt = rand(rng,0:48)/8
        a = draw()
        t = x.t+dt
        v = x.v+a*dt
        s = x.s+(x.v+v)*dt/2
        y = i%5==0 ? Node(t,draw(),draw(),a,0.) : Node(t,s,v,a,0.)
        actor = LonActor(draw(),draw(),draw())
        front = isodd(i)
        h = i%4==0 ? 0. : rand(rng,0:32)/8
        rule = GapConstraint(actor; side=front ? :front : :rear, gap=rand(rng,0:40)/8,
                             headway=h, atol=i%3==0 ? 0. : 1e-9)
        answer, time = reference_clearance(Q,x,y,rule)
        result = edge_clearance(x,y,rule)
        err, dt_err = abs(result.margin-Float64(answer)), abs(result.time-Float64(time))
        @assert err <= 1e-11 && dt_err <= 1e-12 "i=$i x=$x y=$y rule=$rule result=$result expected=($answer,$time)"
        @assert result.feasible == (answer >= -Q(rule.atol))
        largest_error = max(largest_error,err)
        largest_time_error = max(largest_time_error,dt_err)
        interior += result.source === :interior
        feasible += result.feasible
        reversals += (front ? x.v*v : actor_v(actor,x.t)*actor_v(actor,y.t)) < 0
        hidden += !result.feasible && edge_clearance(x,x,rule).feasible &&
                  edge_clearance(y,y,rule).feasible && result.source === :interior
    end
    println("clearance seed=$seed n=$n interior=$interior reversals=$reversals feasible=$feasible",
            " hidden=$hidden max_margin_error=$largest_error max_time_error=$largest_time_error")
end

function scenario_rules(rng,start)
    function rule(front)
        v = rand(rng,0:4)
        a = rand(rng,-1:1)/2
        gap = rand(rng,1:6)/2
        headway = rand(rng,0:4)/4
        distance = gap+headway*(front ? start.v : v+a*start.t)+rand(rng,0:12)/2
        s = start.s+(front ? distance : -distance)-v*start.t-a*start.t^2/2
        return GapConstraint(LonActor(s,v,a); side=front ? :front : :rear, gap, headway)
    end
    return (rule(true),rule(false))
end

function check_rules(x,y,rules)
    return all(c->first(reference_clearance(Float64,x,y,c)) >= -c.atol,rules)
end

# Exercise cancellation in time, position and the headway term. Only compare
# the rounded diagnostics when the minimum margin fits in Float64.
function audit_scales(n, seed)
    rng = MersenneTwister(seed)
    Q = Rational{BigInt}
    compared = 0
    for i in 1:n
        draw() = ldexp(randn(rng),rand(rng,-1050:1020))
        x = Node(draw(),draw(),draw(),0.,0.)
        y = Node(x.t+abs(draw()),draw(),draw(),draw(),0.)
        c = GapConstraint(LonActor(draw(),draw(),draw()); gap=abs(draw()),
                          side=isodd(i) ? :front : :rear,
                          headway=i%3==1 ? 0. : abs(draw()), atol=i%3==0 ? 0. : 1e-9)
        answer, time = reference_clearance(Q,x,y,c)
        isfinite(Float64(answer)) || continue
        r = edge_clearance(x,y,c)
        expected = answer >= -Q(c.atol)
        @assert r.feasible == expected && JuliaFunAStar._traffic_feasible((c,),x,y)==expected
        @assert isapprox(r.margin,Float64(answer);rtol=1e-10,atol=1e-310) "clearance i=$i"
        @assert isapprox(r.time,Float64(time);rtol=1e-9,atol=1e-310) "time i=$i"
        compared += 1
    end
    @assert compared > n÷2
    println("extreme_scales seed=$seed n=$n finite_reference=$compared")
end
