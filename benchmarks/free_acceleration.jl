# Independently integrate the returned controls. The generating commands
# are hidden from the solver. Use --stress for one million general requests.
using Random
include(joinpath(@__DIR__,"..","traj","traj_final.jl"))
using .JuliaFunTraj
include("motion_fixtures.jl")

function audit_command(s,g,lim,tr,deadline;timed=false)
    @assert tr.feasible
    ts, js = tr.profile.times, tr.profile.jerks
    @assert length(ts)==length(js) && all(h->isfinite(h) && h>=0,ts)
    @assert all(j->lim.j_min-1e-8 <= j <= lim.j_max+1e-8,js)
    actual, vmax, vmin, amax, amin = measure(s,ts,js)
    @assert lim.v_min-1e-6 <= vmin <= vmax <= lim.v_max+1e-6
    @assert lim.a_min-1e-6 <= amin <= amax <= lim.a_max+1e-6
    err = max(abs(actual.p-g.p),abs(actual.v-g.v))
    @assert err<=1e-6 && sum(ts)<=deadline+1e-6
    timed && @assert abs(sum(ts)-deadline)<=1e-6
    return err
end

function general(n)
    worst = 0.
    for kind in 1:10
        rng=MersenneTwister(819+kind)
        for i in 1:n
            s,endpoint,lim,h=fixture(rng,kind)
            g=PVA(endpoint.p,endpoint.v,NaN)
            try
                base=solve_totg(s,g,lim;free_acceleration=true,brake=false)
                worst=max(worst,audit_command(s,g,lim,base,h))
                fixed=solve_totg_timed(s,g,lim,h;base,free_acceleration=true)
                worst=max(worst,audit_command(s,g,lim,fixed,h;timed=true))
            catch
                @error "free terminal acceleration" kind i s g lim h
                rethrow()
            end
        end
    end
    println("seeds=820:829 general=$(10n) timed=$(10n) max_error=$worst")
end

# For these targets, terminal velocity alone proves a lower time bound:
# acceleration starts at zero and already follows the largest permitted
# jerk until the cap, then the largest permitted acceleration.
function fastest_speed(n)
    rng = MersenneTwister(817)
    worst = 0.
    for i in 1:n
        direction = isodd(i) ? 1. : -1.
        s = PVA(randn(rng),direction*rand(rng),0.)
        cap, jerk = .25+2rand(rng), .5+3rand(rng)
        T = rand(rng)*3+.02
        rise = min(T,cap/jerk)
        endpoint = first(measure(s,[rise,T-rise],[direction*jerk,0.]))
        lim = Limits(abs(endpoint.v)+.1,-abs(endpoint.v)-.1,cap,-cap,jerk,-jerk)
        g = PVA(endpoint.p,endpoint.v,NaN)
        base = solve_totg(s,g,lim;free_acceleration=true,brake=false)
        audit_command(s,g,lim,base,T)
        worst = max(worst,abs(sum(base.profile.times)-T))
    end
    println("seed=817 speed_bound=$n max_time_error=$worst")
    @assert worst <= 1e-7
end

# When acceleration points toward a speed bound, even the strongest
# opposing jerk incurs a minimum excursion. Use exact arithmetic on the
# rounded inputs to distinguish an impossible horizon from a solver miss.
function unavoidable(s,lim,duration)
    iszero(s.a) && return false
    Q = Rational{BigInt}
    j = Q(s.a>0 ? lim.j_min : lim.j_max)
    u = min(Q(duration),-Q(s.a)/j)
    v = Q(s.v)+Q(s.a)*u+j*u^2/2
    return s.a>0 ? v>Q(lim.v_max) : v<Q(lim.v_min)
end

function rounded_inputs(n)
    rng = MersenneTwister(5121)
    blocked = 0
    for i in 1:n
        start,endpoint,l,h = fixture(rng,rand(rng,1:10))
        s = PVA{Float32}(start.p,start.v,start.a)
        g = PVA{Float32}(endpoint.p,endpoint.v,NaN32)
        lim = Limits{Float32}(l.v_max,l.v_min,l.a_max,l.a_min,l.j_max,l.j_min)
        base=solve_totg(s,g,lim;free_acceleration=true,brake=false)
        if unavoidable(s,lim,h)
            blocked += 1
            if base.feasible
                # An earlier arrival, before the excursion, can be legal.
                @assert !unavoidable(s,lim,sum(base.profile.times))
                audit_command(s,g,lim,base,h)
                @assert !solve_totg_timed(s,g,lim,h;base,free_acceleration=true).feasible
            end
            continue
        end
        audit_command(s,g,lim,base,h)
        fixed=solve_totg_timed(s,g,lim,h;base,free_acceleration=true)
        audit_command(s,g,lim,fixed,h;timed=true)
    end
    println("seed=5121 rounded=$n unavoidable=$blocked verified=$(n-blocked)")
end

# Preserve the independently replayed recovery period. Only the suffix
# must satisfy the box, because these initial speeds already exceed it.
function recovered_time(n)
    lim = Limits(1.,-1.,1.,-1.,1.,-1.)
    rng = MersenneTwister(883)
    worst = 0.
    for i in 1:n
        pol = iseven(i) ? 1. : -1.
        s = PVA(randn(rng),pol*(1+rand(rng)),pol*randn(rng)*.2)
        prefix, recovered = brake_to_feasible(s,lim)
        h = rand(rng)*.9+.1
        horizon = h+sum(prefix.times)
        u = -pol*(.1+.8rand(rng))
        g = PVA(recovered.p+recovered.v*h+recovered.a*h^2/2+u*h^3/6,
                recovered.v+recovered.a*h+u*h^2/2,NaN)
        base = solve_totg(s,g,lim;free_acceleration=true)
        @assert base.feasible && sum(base.profile.times) <= horizon+1e-6
        result = solve_totg_timed(s,g,lim,horizon;base,free_acceleration=true)
        @assert result.feasible && abs(sum(result.profile.times)-horizon)<=1e-6
        k = length(prefix.times)
        anchor = first(measure(s,prefix.times,prefix.jerks))
        for tr in (base,result)
            @assert tr.profile.jerks[1:k] == prefix.jerks
            @assert tr.profile.times[1:k-1] == prefix.times[1:k-1]
            @assert tr.profile.times[k] >= prefix.times[k]
            times = tr.profile.times[k:end]
            times[1] -= prefix.times[k]
            endstate, vmax, vmin, amax, amin = measure(anchor,times,tr.profile.jerks[k:end])
            @assert -1-1e-6 <= vmin <= vmax <= 1+1e-6
            @assert -1-1e-6 <= amin <= amax <= 1+1e-6
            @assert all(j->abs(j)<=1,tr.profile.jerks)
            worst = max(worst,abs(endstate.p-g.p),abs(endstate.v-g.v))
        end
    end
    @assert worst < 1e-6
    println("seed=883 recovery=$n max_error=$worst")
end

isempty(ARGS) || ARGS in (["--smoke"],["--stress"]) || error("use --smoke or --stress")
general(ARGS==["--stress"] ? 100000 : isempty(ARGS) ? 300 : 10)
fastest_speed(ARGS==["--stress"] ? 100000 : isempty(ARGS) ? 1000 : 20)
rounded_inputs(ARGS==["--smoke"] ? 30 : 3000)
recovered_time(ARGS==["--stress"] ? 10000 : isempty(ARGS) ? 500 : 20)
