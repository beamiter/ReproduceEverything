# Called by full_gradient.py --compare. Only one PyTorch tensor is buffered at a time.
using BimanualACT, LinearAlgebra
import JSON3, ZipArchives

const GRADIENT_LIMITS = (loss_atol=1e-4, tensor_atol=3e-5, tensor_rtol=0.01, global_rtol=0.001)

function compare_tensor(name, actual, reference)
    size(actual) == size(reference) || throw(DimensionMismatch(name))
    err2 = ref2 = peak = 0.0
    index = 1
    for i in eachindex(actual,reference)
        x, y = Float64(actual[i]), Float64(reference[i])
        isfinite(x) && isfinite(y) || error("Nonfinite gradient in $name at $i")
        err2 += abs2(x-y)
        ref2 += abs2(y)
        if abs(x-y) > peak
            peak, index = abs(x-y), i
        end
    end
    reference_l2, error_l2 = sqrt(ref2), sqrt(err2)
    bound = max(GRADIENT_LIMITS.tensor_atol, GRADIENT_LIMITS.tensor_rtol*reference_l2)
    (;name, count=length(actual), reference_l2, error_l2, max_abs=peak, index,
      julia=actual[index], pytorch=reference[index], passed=error_l2 <= bound)
end

function compare_tensors(io, specs, gradients)
    names = [s.name for s in specs]
    length(names) == length(gradients) && Set(names) == keys(gradients) ||
        error("PyTorch and Julia must cover the same tensors exactly once")
    rows = map(specs) do spec
        d = gradients[spec.name]
        Tuple(spec.shape) == size(d) || throw(DimensionMismatch(spec.name))
        reference = read!(io,similar(d))
        ENDIAN_BOM == 0x04030201 || map!(ltoh,reference,reference)
        compare_tensor(spec.name,d,reference)
    end
    eof(io) || error("Trailing gradient data")
    rows
end

function compare_case(path, spec)
    policy = Symbol(spec.policy)
    p = load_policy(policy)
    z = ZipArchives.ZipReader(read(joinpath(@__DIR__,"..","test","$policy.zip")))
    chunks = JSON3.read(ZipArchives.zip_readentry(z,"trace.json")).chunks
    rgb = reshape(ZipArchives.zip_readentry(z,"0.rgb"),3,640,480)
    q = Float32.(chunks[1].state)
    targets = Float32.(reduce(hcat,chunks[2].actions))
    g = full_gradient(p,rgb,q,targets;valid_steps=spec.valid_steps,beta=spec.beta,
                      noise=Float32.(spec.noise))
    rows = open(io -> compare_tensors(io,spec.tensors,g.grad),path)
    count = sum(r.count for r in rows)
    length(rows) == 153 && count == 51_613_582 || error("Unexpected ACT parameter count")
    loss_errors = (;l1=abs(g.l1-spec.l1),kl=abs(g.kl-spec.kl),total=abs(g.total-spec.total))
    relative_l2 = sqrt(sum(r.error_l2^2 for r in rows)/sum(r.reference_l2^2 for r in rows))
    max_abs = maximum(r.max_abs for r in rows)
    passed = all(r.passed for r in rows) && maximum(loss_errors) <= GRADIENT_LIMITS.loss_atol &&
        relative_l2 <= GRADIENT_LIMITS.global_rtol
    summary = (;policy,valid_steps=spec.valid_steps,beta=spec.beta,count,loss_errors,
               relative_l2,max_abs,passed)
    println(summary)
    (;summary...,tensors=rows)
end

function compare_gradients(dir)
    BLAS.set_num_threads(1)
    input = JSON3.read(read(joinpath(dir,"reference.json")))
    cases = [compare_case(joinpath(dir,"$(i-1).f32"),c) for (i,c) in enumerate(input.cases)]
    passed = !isempty(cases) && all(c.passed for c in cases)
    report = (;torch=input.torch,julia=string(VERSION),limits=GRADIENT_LIMITS,passed,cases)
    path = joinpath(mkpath(joinpath(@__DIR__,"..","runs")),"gradient_comparison.json")
    open(io -> JSON3.write(io,report),path,"w")
    passed || error("Gradient comparison failed. See $path")
end

if abspath(PROGRAM_FILE) == @__FILE__
    compare_gradients(only(ARGS))
end
