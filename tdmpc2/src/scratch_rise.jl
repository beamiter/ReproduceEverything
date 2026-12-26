"""Walker-walk get-up skill trained by episodic CMA-ES.

Deployment reads only the current observation, decision index and a latched
posture class. Training evaluates candidates in separate complete trials.
"""
module Rise

using ...TDMPC2: World, ControlTask, reset!, step!
using LinearAlgebra: I, Symmetric, eigen, norm
using Random: Xoshiro, randn

const TUCK_STEPS = 35
const SIZES = (18, 24, 12, 12)  # supine, prone, low crouch, bent forward
const TRAIN_SEEDS = (1100, 1101, 1232, 1200)

struct Policy
    params::NTuple{4,Vector{Float64}}
    function Policy(rows)
        length(rows) == 4 || throw(ArgumentError("Expected four rise options"))
        p = ntuple(k -> collect(Float64, rows[k]), 4)
        length.(p) == SIZES || throw(DimensionMismatch("Incorrect rise option sizes"))
        all(v -> all(isfinite, v), p) || throw(ArgumentError("Nonfinite parameters"))
        new(p)
    end
end

"""Create a fresh state for each episode. Decision zero also clears the latch."""
mutable struct State
    pose::Int
    start::Int
    State() = new(0,0)
end

pitch(x) = atan(x[2], x[1])

function whichpose(x)
    q = pitch(x)
    (q < -2 || q > 1.65) && return 2
    q < -0.8 && return 1
    q < 0.5 ? 3 : 4
end

# Relative joint angles from neighboring absolute body orientations.
function hinges(x)
    ntuple(6) do i
        b = 2i + 1
        j = (i == 1 || i == 4) ? 1 : b - 2
        atan(x[j+1]*x[b] - x[j]*x[b+1], x[j]*x[b] + x[j+1]*x[b+1])
    end
end

settle(x) = settle!(Vector{Float64}(undef,6),x)
function settle!(a,x)
    h = hinges(x)
    ref = (0.28, -0.19, 0.16)
    kp, kd = (0.90, 0.65, 0.32), (0.029, 0.016, 0.006)
    for i in 1:6
        j = mod1(i,3)
        a[i] = clamp(kp[j]*(ref[j]-h[i])-kd[j]*x[18+i],-1.0,1.0)
    end
    a
end

const TUCK = (0.5,-0.6,0.4,0.5,-0.6,0.4)
tuck() = collect(TUCK)
duration(d) = 2 * (d ÷ 3)

# Two decisions per fitted hip/knee/ankle command, mirrored on both legs.
launch(v,x,j) = launch!(Vector{Float64}(undef,6),v,x,j)
function launch!(a,v,x,j)
    j >= duration(length(v)) && return settle!(a,x)
    i = 3 * (j ÷ 2)
    for k in 1:3
        a[k] = a[k+3] = clamp(v[i+k],-1.0,1.0)
    end
    a
end

# Wait for the observed limbs to settle before the learned get-up. Slow
# resets get a longer tuck, bounded to leave enough time to rise. The first
# gait phase and PD settling interval depend only on the observed posture.
const SETTLE = (2, 4, 0, 0)
const PHASE = (1, 3, 5, 1)

function gait_clock!(s::State,x,t)
    if t==0
        s.pose = s.start = 0
    end
    if s.pose==0
        t<28 && return nothing
        k = whichpose(x)
        rest = (-1.571,2.248,-0.08,0.981)[k]
        ready = abs(pitch(x)-rest)<0.002 && maximum(abs,view(x,16:24))<0.004
        !ready && t<(49,44,52,52)[k] && return nothing
        s.pose,s.start = k,t
    end
    k = s.pose
    j = t-s.start
    clock = j-duration(SIZES[k])-SETTLE[k]
    clock<0 ? nothing : clock+PHASE[k]
end

function rise!(a,s::State,p::Policy,x,t)
    s.pose==0 && return copyto!(a,TUCK)
    launch!(a,p.params[s.pose],x,t-s.start)
end

function action!(s::State,p::Policy,x,t,gait)
    clock = gait_clock!(s,x,t)
    isnothing(clock) ? rise!(Vector{Float64}(undef,6),s,p,x,t) : gait(x,clock)
end

# Training favors a balanced handoff at modest forward speed. This metric
# never replaces the original Control Suite reward in a walk evaluation.
function fitcost(x)
    h = hinges(x)
    err = 2.3*(pitch(x)-0.1)^2 + 5*(x[15]-1.23)^2 + 0.11*(x[17]-0.64)^2 +
          0.10*x[16]^2 + 0.018*x[18]^2
    for i in 1:6
        k = mod1(i, 3)
        err += (0.20,0.16,0.08)[k]*(h[i] - (0.3,-0.4,0.1)[k])^2 +
               (0.001,0.0006,0.00025)[k]*x[18+i]^2
    end
    err
end

function fitness(w, seed, v)
    x = reset!(w; seed)
    for _ in 1:TUCK_STEPS
        x, _ = step!(w, tuck())
    end
    # Train on six settling decisions, then allow earlier handoff at runtime.
    n = duration(length(v)) + 6
    score = 0.0
    for i in 1:n
        x, _ = step!(w, launch(v, x, i-1))
        q = fitcost(x)
        score += (i/n)^5 * (0.95*exp(-2.8q) + 0.6*exp(-0.55q) - 0.25*log(1+q) -
                             1.2*max(0.0, x[15]-1.31))
    end
    score
end

# Full-covariance CMA-ES. Every candidate runs its own training episode
# from the standard seeded reset, including all 35 initial decisions.
function optimize(f, d, generations, population, rng)
    k = population ÷ 2
    weights = log.(k+0.5) .- log.(1:k)
    weights /= sum(weights)
    mu = inv(sum(abs2, weights))
    cc = (4+mu/d)/(4+d+2mu/d)
    cs = (mu+2)/(d+mu+5)
    c1 = 2/((d+1.3)^2+mu)
    cm = min(1-c1, 2*(mu-2+1/mu)/((d+2)^2+mu))
    damp = 1+cs+max(0.0, 2*sqrt((mu-1)/(d+1))-2)
    chi = sqrt(d)*(1-1/(4d)+1/(21d^2))
    pc, ps, m = zeros(d), zeros(d), zeros(d)
    C = Matrix{Float64}(I, d, d)
    sigma = 0.54
    best, winner = -Inf, copy(m)
    for i in 1:generations
        lam, B = eigen(Symmetric(C))
        sc = sqrt.(max.(lam, 1e-9))
        Y = B*(randn(rng,d,population).*sc)
        Z = m .+ sigma*Y
        values = [f(Z[:,j]) for j in 1:population]
        elite = sortperm(values, rev=true)[1:k]
        if values[first(elite)] > best
            best, winner = values[first(elite)], Z[:,first(elite)]
        end
        P = Y[:,elite]
        y = P*weights
        m .+= sigma.*y
        ps = (1-cs)*ps + sqrt(cs*(2-cs)*mu)*B*((B'*y)./sc)
        h = norm(ps)/sqrt(1-(1-cs)^(2i)) < chi*(1.4+2/(d+1))
        pc = (1-cc)*pc + h*sqrt(cc*(2-cc)*mu)*y
        C = (1-c1-cm+(h ? 0.0 : c1*cc*(2-cc)))*C + c1*pc*pc' + cm*(P.*weights')*P'
        sigma = min(0.85, sigma*exp(cs/damp*(norm(ps)/chi-1)))
    end
    isfinite(best) || error("No finite candidate")
    winner
end

"""Fit all four options from zero means, without reading any checkpoint.

Use single-threaded BLAS for reproducibility. Exactly 3240 short episodes
run at the defaults. No training seed is an input to the deployed controller.
"""
function train(; generations::Int=45, population::Int=18, seed::Int=123)
    generations > 0 && population >= 2 || throw(ArgumentError("Invalid CMA-ES budget"))
    w = World(ControlTask("walker-walk"); seed=1000)
    try
        params = ntuple(4) do k
            optimize(v -> fitness(w, TRAIN_SEEDS[k], v), SIZES[k], generations,
                     population, Xoshiro(seed))
        end
        Policy(params)
    finally
        close(w)
    end
end

end
