"""Link Lux + Enzyme StableHLO directly into a jitted XLA rollout.

Only tracing/lowering touches Python. No Python callbacks, DLPack transfers or
Julia processes in the training loop. The functions in export.jl are shape
polymorphic: only tensor types depend on the three sample dimensions.
"""
from collections import Counter
from functools import partial
from hashlib import sha256
import inspect
import json
from pathlib import Path
import re

import jax
from jax.extend import core
from jax.interpreters import mlir
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import func
import jax.numpy as jnp

BF16, F32 = jnp.bfloat16, jnp.float32
_KERNELS = {"affine_bf16", "affine_f32", "vjp_bf16", "vjp_f32", "elu", "elu_vjp", "silu", "silu_vjp"}
_NEEDS_CTX = "ctx" in inspect.signature(mlir.aval_to_ir_type).parameters
_TYPE = re.compile(r"tensor<((?:\d+x)+)(bf16|f32|i1)>")


class LuxGraphs:
    def __init__(self, directory):
        path = Path(directory)
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest["abi"] != 1 or set(manifest["hashes"]) != _KERNELS:
            raise ValueError("Incompatible Lux graphs. Re-run export.jl")
        if manifest["source"] != sha256(Path(__file__).with_name("export.jl").read_bytes()).hexdigest():
            raise ValueError("export.jl has changed. Regenerate the graphs before training")
        self.manifest = manifest
        self.modules = {}
        self.lowerings = Counter()
        self.networks = Counter()
        for name, digest in manifest["hashes"].items():
            code = (path / f"{name}.mlir").read_bytes()
            if sha256(code).hexdigest() != digest:
                raise ValueError(f"Corrupt Lux graph {name}")
            self.modules[name] = code.decode()
        self.affine = self._with_vjp("affine_bf16", "vjp_bf16")
        self.mixed = self._with_vjp("affine_mixed", "vjp_f32")
        self.full = self._with_vjp("affine_f32", "vjp_f32")
        self.elu = self._with_vjp("elu", "elu_vjp")
        self.silu = self._with_vjp("silu", "silu_vjp")

    def specialize(self, name, x, *args):
        # No substitution of constants, operation names or dimension numbers.
        # The exported kernels contain only matrix products, bias reductions
        # and pointwise ops. A width-dependent statistic cannot be templated.
        dims = self.manifest["shapes"]
        sizes = {dims["batch"]: x.shape[0]}
        if name.startswith(("affine_", "vjp_")):
            sizes.update({dims["input"]: x.shape[1], dims["output"]: args[0].shape[1]})
        else:
            sizes[dims["output"]] = x.shape[1]

        def tensor_type(match):
            shape = "".join(f"{sizes[int(n)]}x" for n in match[1].split("x")[:-1])
            return f"tensor<{shape}{match[2]}>"

        template = "affine_bf16" if name == "affine_mixed" else name
        return _TYPE.sub(tensor_type, self.modules[template])

    def _with_vjp(self, forward, reverse):
        def primal(*xs):
            return _lux.bind(*xs, graphs=self, name=forward)[0]

        f = jax.custom_vjp(primal)

        def fwd(*xs):
            return primal(*xs), xs

        def bwd(xs, dy):
            if forward == "affine_mixed":
                # As in JAX's mixed dot transpose, the upstream cotangent
                # and products stay fp32 until the input cotangent cast.
                values = [x.astype(F32) for x in xs]
                grads = _lux.bind(*values, dy, graphs=self, name=reverse)
                return tuple(d.astype(x.dtype) for x, d in zip(xs, grads, strict=True))
            return tuple(_lux.bind(*xs, dy, graphs=self, name=reverse))

        f.defvjp(fwd, bwd)
        return f

    def linear(self, x, w, b, *, bf16=True, round_output=True):
        """Apply the exported Dense to any number of leading batch axes."""
        x2 = x.reshape(-1, x.shape[-1])
        if bf16:
            x2, w = x2.astype(BF16), w.astype(BF16)
        if bf16 and round_output:
            y = self.affine(x2, w, b)
        elif bf16:
            y = self.mixed(x2, w, b)
        else:
            y = self.full(x2.astype(F32), w.astype(F32), b)
        return y.reshape(*x.shape[:-1], w.shape[-1])

    def activation(self, act, h):
        if act is jax.nn.elu:
            fn = self.elu
        elif act is jax.nn.silu or act is jax.nn.swish:
            fn = self.silu
        else:
            raise ValueError(f"Unsupported activation {act}")
        return fn(h.reshape(-1, h.shape[-1])).reshape(h.shape)

    def audit(self):
        return dict(kernels=self.manifest, jax=jax.__version__, devices=[str(d) for d in jax.devices()],
                    backend=jax.default_backend(), networks=dict(self.networks), lowerings=dict(self.lowerings))


_lux = core.Primitive("lux_reactant")
_lux.multiple_results = True


def _abstract(x, *args, graphs, name):
    del graphs
    if x.ndim != 2:
        raise ValueError(f"{name} requires a matrix")
    if name.startswith(("affine_", "vjp_")):
        w, b, *_ = args
        dtype = F32 if name.endswith("f32") else BF16
        if x.dtype != dtype or w.dtype != dtype or b.dtype != F32:
            raise TypeError(f"Bad Lux argument types {x.dtype}, {w.dtype}, {b.dtype}")
        if w.ndim != 2 or x.shape[1] != w.shape[0] or b.shape != (w.shape[1],):
            raise ValueError(f"Bad Dense shapes {x.shape}, {w.shape}, {b.shape}")
        y = jax.core.ShapedArray((x.shape[0], w.shape[1]), jnp.dtype(F32))
        if name.startswith("vjp_"):
            if args[2].shape != y.shape or args[2].dtype != F32:
                raise ValueError("Invalid cotangent")
            return x, w, b
        return (y,)
    if x.dtype != F32 or any(a.shape != x.shape or a.dtype != F32 for a in args):
        raise TypeError(f"Bad activation operands {x} {args}")
    return (x,)


def _lower(ctx, *values, graphs, name):
    src = ir.Module.parse(graphs.specialize(name, *ctx.avals_in))
    main = ir.SymbolTable(src.operation)["main"]
    signature = main.type
    if name == "affine_mixed":
        # Request the fp32 accumulator of the Lux Dense directly. Casting
        # f32 -> bf16 -> f32 before a float dot is unsafe: XLA can erase both
        # conversions. This preserves the bf16 operands in the dot itself.
        (dot,) = [op for op in main.entry_block.operations
                  if op.operation.name == "stablehlo.dot_general"]
        dot.result.set_type(signature.results[0])
        src.operation.verify()
    if list(signature.inputs) != [v.type for v in values]:
        raise TypeError(f"Reactant {name} signature does not match XLA inputs")
    # Reactant also returns any donated inputs after the requested results.
    # Ignore these trailing aliases. The XLA inliner removes the unused values.
    module = ctx.module_context
    # The two published runtimes use JAX 0.7 and 0.12 respectively.
    wanted = [mlir.aval_to_ir_type(module, a) if _NEEDS_CTX else mlir.aval_to_ir_type(a)
              for a in ctx.avals_out]
    results = list(signature.results)
    if results[:len(wanted)] != wanted:
        raise TypeError(f"Reactant {name} signature does not match XLA outputs")
    symbol = mlir.merge_mlir_modules(module.module, f"lux_{name}", src, dst_symtab=module.symbol_table)
    call = func.CallOp(results, ir.FlatSymbolRefAttr.get(symbol), list(values))
    graphs.lowerings[name] += 1
    return list(call.results)[:len(wanted)]


_lux.def_abstract_eval(_abstract)
_lux.def_impl(lambda *xs, **kw: jax.jit(partial(_lux.bind, **kw))(*xs))
mlir.register_lowering(_lux, _lower)
