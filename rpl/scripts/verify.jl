"""Run both students and all teacher networks against independent CPU references."""
module RPLVerification
using RPL, JSON3, SHA, Statistics, ZipArchives, LinearAlgebra

# Exactly representable Float32 values. Upstream oracles used this sequence
# with shape (12, features) in C order. First sample exercises zero input.
function inputs(n,seed)
    x = Int64.(seed:seed+12n-1)
    values = Float32.(((x.^2 .+ 813x .+ 79) .* 17399 .% 65521) .- 32760) ./ 65536f0
    a = reshape(values,n,12)
    a[:,1] .= 0
    return a
end

function compare(actual,ref)
    expected = reduce(hcat,Vector{Float32}.(ref))
    size(actual) == size(expected) || error("incorrect inference shape")
    delta = abs.(actual .- expected)
    maximum(delta) < 5f-5 || error("reference mismatch: max |error| = $(maximum(delta))")
    return (;max_abs=maximum(delta),mean_abs=mean(delta),count=length(delta))
end

"""
Replay the exact observations seen by each policy in scripts/evaluate.jl.
The little-endian Float32 rows contain the 5761 lower-body inputs (the
first 575 also feed the upper body) followed by 29 ONNX Runtime outputs.
Use one call per tick as in the controller, without re-simulating a
potentially divergent trajectory on a different machine.
"""
function replay(archive,name,model)
    bytes = ZipArchives.zip_readentry(archive,string(name)*".f32")
    rows = reshape(reinterpret(Float32,bytes),5761+29,400)
    errors = Matrix{Float32}(undef,29,400)
    for (i,row) in enumerate(eachcol(rows))
        actual = RPL.student_action(model,row[1:575],row[576:5759],row[5760:5761])
        errors[:,i] .= abs.(actual .- row[5762:end])
    end
    maximum(errors) < 5f-5 || error("sim2sim replay mismatch for $name: $(maximum(errors))")
    return (;max_abs=maximum(errors),mean_abs=mean(errors),frames=size(rows,2),count=length(errors))
end

function verify(root)
    archive = ZipArchives.ZipReader(read(joinpath(@__DIR__,"..","test","data","sim2sim.zip")))
    ref = JSON3.read(read(joinpath(@__DIR__,"..","test","data","reference.json"),String))
    files = RPL.checkpoint_paths(root)
    digest(path) = bytes2hex(open(sha256,path))
    x,upper,z,v = inputs(575,1),inputs(575,1),inputs(5184,7),inputs(2,77)
    upper[:,2] .= inputs(575,317)[:,2]
    v[1,:] .= ref.velocity
    students = map((:holosoma,:original)) do name
        path = getproperty(files,name)
        model = RPL.load_student(path)
        actions = RPL.student_action(model,x,z,v;upper)
        for i in axes(x,2)
            single = RPL.student_action(model,x[:,i],z[:,i],v[:,i];upper=upper[:,i])
            maximum(abs.(single-actions[:,i])) < 5f-5 || error("batch/single discrepancy")
        end
        (;name,sha256=digest(path),action=compare(actions,ref[name]),sim2sim=replay(archive,name,model))
    end
    critic,scan = inputs(620,140),inputs(160,13)
    teachers = RPL.load_teachers(root)
    routed = RPL.expert_action(teachers,x,scan,repeat(0:3,3))
    experts = map(1:4) do i
        name = RPL.TERRAINS[i]
        a = RPL.expert_action(teachers[i],x,scan)
        c = RPL.expert_value(teachers[i],critic,scan)
        maximum(abs.(routed[:,i:4:end]-a[:,i:4:end])) < 5f-5 || error("teacher routing error")
        (;name,sha256=digest(files.teachers[i]),action=compare(a,ref[name].actor),
          value=compare(c,ref[name].critic))
    end
    return (;julia=string(VERSION),onnxruntime=ref.onnxruntime,torch=ref.torch,samples_per_model=12,
            students,experts)
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    length(ARGS)==1 || error("usage: julia --project=. scripts/verify.jl RPL_ROOT")
    BLAS.set_num_threads(1)
    JSON3.pretty(verify(ARGS[1]))
    println()
end
end
