# Compare three public flow interfaces with the same noise, times and state.
# Run from the repository root with --project=e2e after instantiating exp.
using Random, Flux
include(joinpath(@__DIR__,"..","e2e","e2e_final.jl"))
include(joinpath(@__DIR__,"..","diffusion","diffusion_final.jl"))
insert!(LOAD_PATH,2,joinpath(@__DIR__,"..","exp"))
try
    include(joinpath(@__DIR__,"..","exp","exp_final.jl"))
finally
    deleteat!(LOAD_PATH,2)
end
const D = JuliaFunDiffusion
const E = JuliaFunExperiments
const J = JuliaFunE2E

function draws(n)
    rng = MersenneTwister(7100)
    maximum_error = 0.
    for i in 1:n
        batch = rand(rng,1:7)
        rank = mod1(i,5)
        dims = ntuple(d -> d==rank ? batch : d==1 && isodd(i) ? batch : rand(rng,1:4),rank)
        data = randn(rng,Float32,dims)
        z = randn(rng,Float32,dims)
        times = rand(rng,Float32,batch)
        times[1] = 0
        times[end] = 1
        t = reshape(times,ntuple(d->d==mod1(i,3) ? batch : 1,mod1(i,3)))
        exp_sample = E.flow_matching_pair(rng,data;times=t,noise=z)
        e2e_sample = J.sample_optimal_transport(data;times=t,noise=z,rng)
        pure = D.rf_interpolate(z,data,t)
        @assert size(pure) == size(exp_sample.input) == size(e2e_sample[1]) == dims
        @assert exp_sample.target_velocity == e2e_sample[2] == D.rf_target_velocity(data,z)
        @assert vec(exp_sample.times) == e2e_sample[3] == times
        for index in CartesianIndices(data)
            u = Float64(times[index[rank]])
            expected = (1-u)*z[index]+u*data[index]
            for result in (pure,exp_sample.input,e2e_sample[1])
                error = abs(result[index]-expected)
                @assert error <= 4eps(Float32)*max(1.,abs(expected),abs(data[index]),abs(z[index]))
                maximum_error = max(maximum_error,error)
            end
        end
    end
    println("draws=$n ranks=1:5 max_absolute_error=$maximum_error")
end

function solve(api,x,times,noise)
    api===:experiment && return E.flow_matching_pair(MersenneTwister(1),x;times,noise).input
    api===:driving && return first(J.sample_optimal_transport(x;times,noise))
    return D.rf_interpolate(noise,x,times)
end

function time_derivatives()
    rng = MersenneTwister(7101)
    x, noise, u = (randn(rng,Float32,3,4,3) for _ in 1:3)
    times = Float32[.1,.7,.9]
    expected = vec(sum(u .* (x-noise);dims=(1,2)))
    for api in (:experiment,:driving,:diffusion)
        dx,dt,dn = Flux.gradient((a,b,c)->sum(u .* solve(api,a,b,c)),x,times,noise)
        @assert dt ≈ expected
        @assert dx ≈ u .* reshape(times,1,1,:)
        @assert dn ≈ u .* reshape(1 .- times,1,1,:)
    end
    println("time_derivatives=true target_derivatives=true noise_derivatives=true")
end

function integrate(api,method,x,a,b)
    f(y,t) = a .* y .+ b .* t
    api===:experiment && return E.integrate_flow(f,x;steps=8,method)
    api===:driving && return J.integrate_velocity(
        (y,t,enc)->f(y,reshape(t,1,:)),x,nothing;n_steps=8,method)
    return D.integrate_field(f,x;K=8,method)
end

function discretization()
    # For x' = a*x + b*t the derivative of one explicit RK step with
    # respect to its input is the method's stability polynomial in a*h.
    rng = MersenneTwister(7102)
    x,a,b,u = (randn(rng,Float32,5,5) for _ in 1:4)
    z = Float64.(a) ./ 8
    for (method,order) in ((:euler,1),(:heun,2),(:midpoint,2),(:rk4,4))
        expected = u .* sum(z.^i ./ factorial(i) for i in 0:order).^8
        baseline = integrate(:experiment,method,x,a,b)
        largest = 0.
        for api in (:experiment,:driving,:diffusion)
            flow(y) = integrate(api,method,y,a,b)
            @assert flow(x) ≈ baseline
            g = only(Flux.gradient(y->sum(u .* flow(y)),x))
            err = maximum(abs.(g-expected)./(1 .+ abs.(expected)))
            @assert err < 2e-6
            largest = max(largest,err)
        end
        println("method=$method state_derivative_normalized_error=$largest")
    end
end

isempty(ARGS) || ARGS in (["--smoke"],["--stress"]) || error("use --smoke or --stress")
draws(ARGS==["--stress"] ? 20000 : isempty(ARGS) ? 2000 : 50)
time_derivatives()
discretization()
