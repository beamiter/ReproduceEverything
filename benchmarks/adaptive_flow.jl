# CPU accuracy and field-call audit for the fixed and adaptive samplers.
# Includes analytic intermediate states. No simulation or saved data.
using Random
include(joinpath(@__DIR__,"..","diffusion","diffusion_final.jl"))
using .JuliaFunDiffusion

# v = (1 + t) x, x(0) = 1. Use a smooth, nonautonomous test for each
# fixed scheme to detect accidental reuse of one slope for another.
function fixed_orders()
    x = ones(1,1)
    buffer = similar(x)
    field(y,t) = (buffer .= (1 .+ t) .* y)
    for (method,order) in ((:euler,1),(:heun,2),(:midpoint,2),(:rk4,4))
        error(K) = abs(only(integrate_field(field,x;K,method)) - exp(1.5))
        ratio = log2(error(32)/error(64))
        @assert abs(ratio-order)<0.12
        println("method=$method observed_order=$ratio")
    end
end

# The real and imaginary parts of z' = (a+i*b)cos(t)*z have a closed
# form at arbitrary times, for both forward and reverse integration.
function oscillators(n,seed)
    rng = MersenneTwister(seed)
    worst = dense_error = reverse_error = 0.
    evaluations = rejected = 0
    samples = range(0.,1.;length=21)
    opts = (;rtol=1e-8,atol=1e-10,initial_step=1.)
    for i in 1:n
        batch = rand(rng,1:8)
        a = rand(rng,batch).*2 .- 1
        b = rand(rng,batch).*20 .- 10
        init = randn(rng,2,batch)
        function field!(out,x,t)
            for j in axes(x,2)
                c = cos(t[j])
                out[1,j] = c*(a[j]*x[1,j]-b[j]*x[2,j])
                out[2,j] = c*(b[j]*x[1,j]+a[j]*x[2,j])
            end
        end
        z0 = complex.(init[1,:],init[2,:])
        lambda = complex.(a,b)
        # An exact scalar complex exponential per column is independent
        # of the real-valued matrix operations in the integrator.
        function error(x,t)
            truth = z0 .* exp.(lambda .* sin(t))
            return maximum(abs.(complex.(x[1,:],x[2,:]) .- truth) ./ (1 .+ abs.(truth)))
        end
        r = adaptive_integrate_field(field!,init;opts...,saveat=samples,inplace=true)
        back = adaptive_integrate_field(field!,r.state;opts...,tspan=(1,0),inplace=true)
        @assert r.evaluations == 1+6*(r.accepted+r.rejected)
        @assert r.max_error_ratio <= 1 && back.max_error_ratio <= 1
        @assert r.time == 1 && back.time == 0 && r.saved[:,:,end] == r.state
        worst = max(worst,error(r.state,1.))
        reverse_error = max(reverse_error,error(back.state,0.))
        for (index,t) in enumerate(samples)
            dense_error = max(dense_error, error(view(r.saved,:,:,index),t))
        end
        evaluations += r.evaluations
        rejected += r.rejected
    end
    println("oscillators seed=$seed batches=$n endpoint=$worst dense=$dense_error",
            " roundtrip=$reverse_error evaluations=$evaluations rejected=$rejected")
    @assert max(worst,dense_error,reverse_error) < 2e-7
end

function pulse()
    # The integral has a closed form even when the peak lies between nodes.
    center, width = 0.381, 0.003
    field(x,t) = width ./ (width^2 .+ (t .- center).^2)
    exact(t) = atan((t-center)/width) + atan(center/width)
    x = zeros(1,1)
    times = range(0.,1.;length=1001)
    for n in (16,64,256,1024)
        endpoint = abs(only(rk4_integrate_field(field,x;K=n))-exact(1.))
        println("pulse method=rk4 K=$n evaluations=$(4n) endpoint=$endpoint")
    end
    for rtol in (1e-4,1e-6,1e-8,1e-10)
        r = adaptive_integrate_field(field,x;rtol,atol=rtol/100,saveat=times)
        endpoint = abs(only(r.state)-exact(1.))
        dense = maximum(abs,vec(r.saved)-exact.(times))
        println("pulse method=adaptive rtol=$rtol evaluations=$(r.evaluations)",
                " accepted=$(r.accepted) rejected=$(r.rejected) endpoint=$endpoint dense=$dense")
        @assert max(endpoint,dense) <= 50rtol
    end
end

# A unit-area triangle that lies wholly between the initial RK nodes.
# Knowing its two edges and its peak is sufficient to resolve each ramp.
function compact_pulse()
    c, w = 3/8, 1/4096
    field(x,t) = max.(0., 1 .- abs.(t .- c) ./ w) ./ w
    u(t) = (t-c)/w
    truth(t) = t < c ? max(0.,1+u(t))^2/2 : 1-max(0.,1-u(t))^2/2
    opts = (;initial_step=1.,rtol=1e-9,atol=1e-11,saveat=range(c-2w,c+2w;length=257))
    x = zeros(1,1)
    for (label, extra) in (("dense", (;)), ("cap", (;max_step=w)), ("stops", (;tstops=(c-w,c,c+w))))
        r = adaptive_integrate_field(field,x;opts...,extra...)
        endpoint = abs(only(r.state)-1)
        dense = maximum(abs, vec(r.saved)-truth.(r.times))
        println("triangle mode=$label evaluations=$(r.evaluations) endpoint=$endpoint dense=$dense")
        if label != "dense"
            @assert max(endpoint,dense) < 1e-10
        end
    end
end

function conditioned()
    rng = MersenneTwister(4403)
    model = FlowVectorField(12,3;hidden_dim=24,time_emb_dim=8,n_hidden=2,rng,T=Float64)
    z, a, b = randn(rng,12,16), randn(rng,3,16), randn(rng,3,16)
    field = (x,t) -> model(x,t,a,b)
    ref = rk4_integrate_field(field,z;K=512)
    refinement = maximum(abs,ref-rk4_integrate_field(field,z;K=256))
    @assert refinement < 1e-10
    for rtol in (1e-4,1e-6,1e-8)
        r = adaptive_integrate_field(field,z;rtol,atol=rtol/100)
        endpoint = maximum(abs,r.state-ref)
        println("conditioned method=adaptive rtol=$rtol evaluations=$(r.evaluations)",
                " endpoint=$endpoint rk4_refinement=$refinement")
        @assert endpoint < 2rtol
    end
end

isempty(ARGS) || ARGS in (["--stress"],["--smoke"]) || error("use --stress or --smoke")
fixed_orders()
oscillators(ARGS==["--stress"] ? 10000 : isempty(ARGS) ? 500 : 10,4402)
pulse()
compact_pulse()
conditioned()
