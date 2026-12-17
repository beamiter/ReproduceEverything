"""Lux training kernels for the upstream XLA simulators. See README.md for the ABI."""
module MotionXLA

import Enzyme
import JSON3
import Lux
import Reactant
using SHA: sha256

# Julia arrays are (features, batch). Reactant reverses the dimensions in StableHLO,
# so the caller's (batch, features) arrays need no layout conversions or host copies.
# These three distinct dimensions occur only in tensor types, never in the arithmetic.
const BATCH, INPUT, OUTPUT = 31, 17, 23

function affine(x, w, b)
    # Accumulation is fp32. For autocast the GEMM rounds once to bf16, *before*
    # adding a float32 bias. Passing b into a fused bf16 Dense would round it too.
    layer = Lux.Dense(size(w, 2) => size(w, 1); use_bias=false)
    y, _ = Lux.apply(layer, x, (; weight=w), (;))
    return y .+ b
end

affine_loss(x, w, b, dy) = sum(affine(x, w, b) .* dy)

function affine_vjp(x, w, b, dy)
    dx, dw, db = zero(x), zero(w), zero(b)
    Enzyme.autodiff(
        Enzyme.Reverse, affine_loss, Enzyme.Active,
        Enzyme.Duplicated(x, dx), Enzyme.Duplicated(w, dw),
        Enzyme.Duplicated(b, db), Enzyme.Const(dy),
    )
    return dx, dw, db
end

# The positive ELU branch must not evaluate exp(large_positive) on the backward pass.
elu(x) = ifelse(x > 0f0, x, expm1(ifelse(x > 0f0, 0f0, x)))
silu(x) = x * Lux.NNlib.sigmoid(x)

function activate(fn, x)
    layer = Lux.WrappedFunction(Base.Fix1(broadcast, fn))
    return first(Lux.apply(layer, x, (;), (;)))
end

activation_loss(fn, x, dy) = sum(activate(fn, x) .* dy)
function activation_vjp(fn, x, dy)
    dx = zero(x)
    Enzyme.autodiff(
        Enzyme.Reverse, activation_loss, Enzyme.Active,
        Enzyme.Const(fn), Enzyme.Duplicated(x, dx), Enzyme.Const(dy),
    )
    return dx
end

function stablehlo(f, args...)
    # Same portable lowering as Reactant.Serialization.export_to_enzymejax. The caller
    # consumes the MLIR directly, including the leading gradient tuple of each VJP.
    Reactant.MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
        mod, _ = Reactant.Compiler.compile_mlir(
            ctx, f, args; argprefix=gensym("exportarg"), drop_unsupported_attributes=true,
            shardy_passes=:to_mhlo_shardings,
        )
        try
            return string(mod)
        finally
            Reactant.MLIR.IR.dispose(mod)
        end
    end
end

sample(T, dims...) = Reactant.to_rarray(zeros(T, dims...))

function export_kernels(path)
    mkpath(path)
    # The exporter only traces shapes. The trainer compiles the combined graph on GPU.
    Reactant.set_default_backend("cpu")
    hashes = Dict{String,String}()
    function save(name, f, args...)
        code = stablehlo(f, args...)
        occursin("stablehlo.", code) || error("empty graph: " * name)
        occursin("custom_call", code) && error("non-portable graph: " * name)
        write(joinpath(path, name * ".mlir"), code)
        hashes[name] = bytes2hex(sha256(code))
        println("Exported ", name, "  ", hashes[name])
        flush(stdout)
    end
    dy = sample(Float32, OUTPUT, BATCH)
    b = sample(Float32, OUTPUT)
    for (name, T) in (("bf16", Reactant.BFloat16), ("f32", Float32))
        x = sample(T, INPUT, BATCH)
        w = sample(T, OUTPUT, INPUT)
        save("affine_" * name, affine, x, w, b)
        save("vjp_" * name, affine_vjp, x, w, b, dy)
    end
    x = sample(Float32, OUTPUT, BATCH)
    for (name, fn) in (("elu", elu), ("silu", silu))
        save(name, z -> activate(fn, z), x)
        save(name * "_vjp", (z, d) -> activation_vjp(fn, z, d), x, dy)
    end
    manifest = (;
        abi=1, shapes=(; batch=BATCH, input=INPUT, output=OUTPUT), hashes,
        versions=(; julia=string(VERSION), lux=string(pkgversion(Lux)),
                  reactant=string(pkgversion(Reactant)), enzyme=string(pkgversion(Enzyme))),
        source=bytes2hex(sha256(read(@__FILE__))),
    )
    write(joinpath(path, "manifest.json"), JSON3.write(manifest))
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=benchmarks xla/export.jl OUTPUT")
    MotionXLA.export_kernels(only(ARGS))
end
