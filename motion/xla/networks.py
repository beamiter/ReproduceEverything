"""Lux MLP adapters for the frozen XMimic and XSoma parameter trees."""
import jax
import jax.numpy as jnp

from lux_hlo import BF16, F32


def normalize(h, gain, bias, eps):
    # Keep the release's fp32 two-pass variance, including XSoma's policy epsilon.
    mean = h.mean(-1, keepdims=True)
    var = ((h - mean) ** 2).mean(-1, keepdims=True)
    return (h - mean) * jax.lax.rsqrt(var + eps) * gain + bias


def mlp(graphs, layers, x, act, *, norm=normalize, eps=1e-5, out_bf16=True,
        out_dtype=F32, defer=False, taps=None, fused=None):
    """Weights are the release's live differentiable pytrees, never constants."""
    shape = (x.shape[-1], *(layer["b"].size for layer in layers))
    graphs.networks["x".join(map(str, shape))] += 1
    inputs = []
    h = x
    for i, layer in enumerate(layers):
        w, b = layer["w"], layer["b"]
        if defer:
            w, b = jax.lax.stop_gradient((w, b))
        # XMimic v2 hoists zero-padding outside the collection loop.
        if w.shape[0] > h.shape[-1]:
            pad = [(0, 0)] * (h.ndim - 1) + [(0, w.shape[0] - h.shape[-1])]
            h = jnp.pad(h, pad)
        xb = h.astype(BF16)
        inputs.append(xb)
        if fused is not None and i + 1 < len(layers):
            value = fused(xb, w, b, layer, None if taps is None else taps[i])
            if value is not None:
                h = value
                continue
        width = b.size
        if w.shape[1] > width:
            b = jnp.pad(b, (0, w.shape[1] - width))
        h = graphs.linear(xb, w, b, round_output=out_bf16)[..., :width]
        if taps is not None:
            h = h + taps[i].astype(F32)
        if i + 1 == len(layers):
            return h.astype(out_dtype), inputs
        if "ln_g" in layer:
            h = norm(h, layer["ln_g"], layer["ln_b"], eps)
        elif "rms_g" in layer:
            h = h * jax.lax.rsqrt(jnp.square(h).mean(-1, keepdims=True) + eps) * layer["rms_g"]
        elif "dyt_a" in layer:
            h = jnp.tanh(layer["dyt_a"] * h) * layer["dyt_g"] + layer["dyt_b"]
        h = graphs.activation(act, h)
    raise ValueError("Empty network")


def deferred_grads(graphs):
    def deferred(xs, dys):
        # One bf16-input, fp32-output Lux product over all time and batch axes.
        out = []
        for x, dy in zip(xs, dys, strict=True):
            xr, dr = x.reshape(-1, x.shape[-1]), dy.reshape(-1, dy.shape[-1])
            dw = graphs.linear(xr.T, dr, jnp.zeros(dr.shape[1], F32), round_output=False)
            out.append({"w": dw, "b": dr.astype(F32).sum(0)})
        return out
    return deferred


def install_xsoma(graphs, v2=False):
    from xsoma import nets

    def apply(layers, x, act, ln_eps=1e-5, out_bf16=False):
        return mlp(graphs, layers, x, act, eps=ln_eps, out_bf16=out_bf16)[0]

    nets.mlp_apply = apply
    if not v2:
        return
    from xsoma import fast, lnk

    def accelerated(layers, x, kind, ln_eps, out, defer=False, taps=None, lnk=False, frozen=False):
        def fused(xb, w, b, layer, tap):
            norm = "ln" if "ln_g" in layer else "rms" if "rms_g" in layer else None
            if norm is None or not kernels.ok(kind, ln_eps, b.size, out, BF16, norm):
                return None
            g, lb = layer[norm + "_g"], layer.get("ln_b")
            if frozen:
                w, b, g, lb = jax.lax.stop_gradient((w, b, g, lb))
            u = graphs.linear(xb, w, jnp.zeros_like(b), round_output=out == BF16).astype(out)
            graphs.networks["xsoma.fused_" + norm] += 1
            return kernels.ln_act(kind, ln_eps, u, tap, b, g, lb, not frozen, BF16, norm)

        return mlp(graphs, layers, x, getattr(jax.nn, kind), eps=ln_eps, out_bf16=out == BF16,
                   defer=defer, taps=taps, fused=fused if lnk else None)

    kernels = lnk
    fast.mlp_apply = accelerated
    fast.deferred_grads = deferred_grads(graphs)


def install_xmimic(graphs, v2=False):
    from xmimic import fast_nets, nets

    def apply(layers, x, act, out_dtype=F32):
        return mlp(graphs, layers, x, act, out_bf16=nets.MM_OUT == BF16, out_dtype=out_dtype)[0]

    def fast(layers, x, act, *, defer=False, taps=None, out_dtype=F32, frozen=False):
        def fused(xb, w, b, layer, tap):
            # best1 fuses the frozen RMSNorm + SiLU tail with the release's XLA FFI.
            if "rms_g" not in layer or xb.ndim != 2 or not fast_nets.ffk.can_rms(w.shape[1]):
                return None
            w, b, gain = jax.lax.stop_gradient((w, b, layer["rms_g"]))
            u = graphs.linear(xb, w, jnp.zeros_like(b)).astype(BF16)
            graphs.networks["xmimic.fused_rms"] += 1
            return fast_nets.rms_silu_bf16(u, b, gain)

        use_ffi = v2 and frozen and act is jax.nn.silu and "ffiwm" in fast_nets.OPTS
        return mlp(graphs, layers, x, act, norm=fast_nets.layer_norm, out_dtype=out_dtype,
                   defer=defer, taps=taps, fused=fused if use_ffi else None)

    nets.mlp_apply = apply
    fast_nets.mlp_apply = fast
    fast_nets.deferred_grads = deferred_grads(graphs)


def install_nabla(graphs):
    from nablapo.nets import actor, critic, mlp as module

    def apply(params, x, act="elu", norm="none", precision="default"):
        if precision != "bf16x":
            raise ValueError(f"Expected NablaMimic's bf16x release configuration, found {precision}")
        shape = (x.shape[-1], *(layer[1].size for layer in params))
        graphs.networks["x".join(map(str, shape))] += 1
        for i, (w, b, *scale) in enumerate(params):
            x = graphs.linear(x, w, b)
            if i + 1 < len(params):
                if scale:
                    x = module.normalize_hidden(x, *scale, norm)
                x = graphs.activation(module.ACTIVATIONS[act], x)
        return x

    module.mlp_apply = actor.mlp_apply = critic.mlp_apply = apply
