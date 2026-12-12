# Shared inputs and independent integration for the trajectory audits.
# Integrate without calling the solver's stepping or limit routines.
function measure(start, times, jerks)
    p, v, a = start.p, start.v, start.a
    vmin = vmax = v
    amin = amax = a
    for (h,j) in zip(times,jerks)
        if j != 0 && 0 < -a/j < h
            extreme = v-a^2/(2j)
            vmin, vmax = min(vmin,extreme), max(vmax,extreme)
        end
        p += v*h + a*h^2/2 + j*h^3/6
        v += a*h + j*h^2/2
        a += j*h
        vmin, vmax = min(vmin,v), max(vmax,v)
        amin, amax = min(amin,a), max(amax,a)
    end
    return PVA(p,v,a), vmax, vmin, amax, amin
end

# Generate feasible endpoints independently. The solver sees only the
# two boundary states and the six bounds, never the witness commands.
function fixture(rng,kind)
    J,K = 0.5+5rand(rng), -0.5-5rand(rng)
    A,L = 0.2+1.7rand(rng), -0.2-1.7rand(rng)
    a0 = L+rand(rng)*(A-L)
    af = L+rand(rng)*(A-L)
    v0, p0 = 2randn(rng), randn(rng)
    if kind in (1,2)
        B = kind==1 ? L+rand(rng)*(af-L) : L
        ts = [(A-a0)/J, 1.5rand(rng), (B-A)/K, kind==1 ? 0. : rand(rng), (af-B)/J]
        js = [J,0.,K,0.,J]
    elseif kind==3
        top = rand(rng,Bool) ? A : max(a0,0.)+(A-max(a0,0.))*rand(rng)
        bot = rand(rng,Bool) ? L : min(af,0.)+(L-min(af,0.))*rand(rng)
        ts = [(top-a0)/J, top==A ? rand(rng) : 0., -top/K, 1.5rand(rng),
              bot/K, bot==L ? rand(rng) : 0., (af-bot)/J]
        js = [J,0.,K,0.,K,0.,J]
    elseif kind in (5,6,7)
        ts = 0.01 .+ 0.8rand(rng,3)
        js = [J,K,J]
    else
        ts = 0.05 .+ 0.4rand(rng,6)
        js = 0.8 .* (K .+ (J-K).*rand(rng,6))
        if kind in (8,9)
            # Bias the entire command into one signed acceleration range.
            a0 = 0.25-measure(PVA(0.,0.,0.),ts,js)[5]
            v0 = 0.5+rand(rng)
        end
    end
    if rand(rng,Bool)
        g = measure(PVA(p0,v0,a0),ts,js)[1]
        p0,v0,a0 = g.p,-g.v,g.a
        reverse!(ts)
        js = -reverse(js)
        J,K = -K,-J
    end
    if rand(rng,Bool)
        p0,v0,a0 = -p0,-v0,-a0
        J,K = -K,-J
        A,L = -L,-A
        js = -js
    end
    s = PVA(p0,v0,a0)
    g,vmax,vmin,amax,amin = measure(s,ts,js)
    pad = kind==3 ? 1e-12 : 0.05+rand(rng)
    if kind==4
        A,L = amax+rand(rng)*0.2, amin-rand(rng)*0.2
    end
    lim = Limits(max(0.,vmax)+pad, min(0.,vmin)-pad, max(A,1e-8), min(L,-1e-8), J,K)
    if kind==5
        lim = Limits(max(0.,vmax)+pad,min(0.,vmin)-pad,max(amax+0.04,0.),min(amin-0.04,0.),J,K)
    elseif kind in (6,7)
        slack = kind==6 ? 0.05 : 1e-12
        lim = Limits(vmax+slack,vmin-slack,amax+slack,amin-slack,J,K)
    elseif kind==8
        lim = Limits(vmax+0.01,vmin-0.01,amax+0.015,amin-0.015,J,K)
    elseif kind==9
        lim = Limits(vmax+0.01,vmin-0.01,max(amax,0.)+0.015,min(amin,0.)-0.015,J,K)
    elseif kind==10
        lim = Limits(vmax+0.05,vmin-0.05,amax+0.01,amin-0.01,J,K)
    end
    @assert lim.v_min <= vmin <= vmax <= lim.v_max
    @assert lim.a_min-1e-12 <= amin <= amax <= lim.a_max+1e-12
    @assert all(j->lim.j_min<=j<=lim.j_max, js)
    return s,g,lim,sum(ts)
end
