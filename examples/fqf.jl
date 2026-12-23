# julia -O0 --startup-file=no --project=rl examples/fqf.jl
module FQFStudy
using Flux, LinearAlgebra, Printf
include(joinpath(@__DIR__, "..", "rl", "rl_final.jl"))
using .JuliaFunRL

# Two distinct terminal reward distributions. To isolate the proposal
# problem, give the value head the curves as features, but fit their scale
# and offset from observed rewards. The standard FQFNetwork uses an IQN.
struct CurvedHead{D}
    linear::D
end
Flux.@layer CurvedHead

function (head::CurvedHead)(x,t)
    features = x[1:1,:] .* t.^2 .+ x[2:2,:] .* (1 .- (1 .- t).^2)
    return reshape(head.linear(reshape(Float32.(features),1,:)),size(t,1),1,:)
end

# For a bin [a,b] of Q(u)=u² its optimal atom is Q((a+b)/2).
# Integrating absolute error gives (a³+b³-2*((a+b)/2)³)/3.
bin_error(a,b) = (a^3+b^3-2*((a+b)/2)^3)/3
distance(t) = bin_error(0,t)+bin_error(t,1)

function run()
    BLAS.set_num_threads(1)
    states = Float32[1 0; 0 1]
    terminal = fill(NaN32,2)
    data = Transition{Vector{Float32}}[]
    for u in ((1:128) .- 0.5) ./ 128
        push!(data,Transition(states[:,1],1,u^2,terminal,true))
        push!(data,Transition(states[:,2],1,1-(1-u)^2,terminal,true))
    end
    model = FQFNetwork(Dense(zeros(Float32,2,2)), CurvedHead(Dense(fill(0.5f0,1,1))))
    target = deepcopy(model)
    opt = Flux.setup(Adam(0.01f0),model)
    for step in 1:400
        step == 201 && Flux.adjust!(opt,0.002f0)
        step == 301 && Flux.adjust!(opt,0.0005f0)
        stats = fqf_update!(model,target,opt,data;delta=0.01)
        @assert isfinite(stats.loss)
    end
    result = model(states)
    t = vec(result.edges[2,:])
    # Equality of distances at the boundary gives 6t²-2t-1=0.
    best = (1+sqrt(7))/6
    u = result.midpoints
    truth = hcat(u[:,1].^2, 1 .- (1 .- u[:,2]).^2)
    error = maximum(abs,result.quantiles[:,1,:] .- truth)
    @printf("updates=400 observations=%d max_midpoint_error=%.7f\n",length(data),error)
    @printf("learned_edges=(%.7f,%.7f) optimal=(%.7f,%.7f)\n",t...,best,1-best)
    @printf("optimal_atom_W1 uniform=%.7f learned_grid=(%.7f,%.7f) optimum=%.7f\n",
            distance(0.5),distance(t[1]),distance(1-t[2]),distance(best))
    @assert error < 0.01
    @assert maximum(abs,t .- [best,1-best]) < 0.002
    @assert max(distance(t[1]),distance(1-t[2])) < distance(0.5)
end
end

abspath(PROGRAM_FILE) == (@__FILE__) && FQFStudy.run()
