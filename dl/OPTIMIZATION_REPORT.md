# Transformer module (`JuliaFunTransformers`)

Headless seq2seq / classifier kernels under `dl/`, Flux-backed, no import-time
training.

## Sampling decode

| Round | Change |
| --- | --- |
| 35 | `greedy_decode(; temperature, top_k)` — temperature `0` keeps argmax |
| 40 | Nucleus / top-p: `greedy_decode(; top_p)` filters after top-k; same order as `exp_final.sample_token` |
| 50 | `sequence_perplexity` — padding-aware `exp(cross-entropy)` |
| 58 | `parameter_count`; `greedy_decode(; repetition_penalty)` |
| 64 | `greedy_decode(; min_p)` / `_sample_logits(; min_p)` relative floor |
| 76 | `greedy_decode(; frequency_penalty)` count-based logit subtract |
| 85 | `sequence_exact_match` — all-non-pad-token sequence accuracy |
| 94 | `greedy_decode(; presence_penalty)` once-per-seen-token subtract |
| 99 | `token_f1` — micro precision / recall / F1 (pad-aware) |

## Verify

```bash
julia --project=dl dl/transformer_final_test.jl
```

## Batch H — decoding correctness and cost

| Change | Defect / effect |
| --- | --- |
| `beam_search_decode` keeps the best finished hypothesis | Finished beams compete for slots; live beams could evict a finished one and then decay below it, so an unfinished, lower-scoring hypothesis was returned (scripted model: `[BOS, EOS]` at log 0.25 lost to `[BOS, A, B, B]` at log 0.175). |
| Decode length check | `greedy_decode` / `beam_search_decode` rejected `max_new_tokens == max_len` although the decoder only ever sees `max_new_tokens` positions (the same length teacher forcing trains on). |
| `token_f1` ignores target padding | Predictions under padded targets counted as false positives, so precision depended on how far the batch was padded. |
| Last-position output projection | `_next_token_logits` projected every decoder position to the vocabulary and kept the last column. |

Greedy-decode benchmark (`benchmarks/transformer.jl`; Julia 1.12.6, one Julia/BLAS
thread, vocab 16,000, d_model 256, 8 heads, 4 layers, d_ff 1,024, source 32 tokens,
48 generated tokens with EOS suppressed, seed 42, 2 warmups, median of 10): one step at
48 positions **31.4 → 15.2 ms** (11.2 → 8.1 MB allocated); full greedy decode
**1,172 → 780 ms** (288 → 213 MB). Tokens were identical; per-step logits agreed within
`rtol=1e-5` (max abs difference 6.6e-7). The decoder still recomputes every position per
step; a KV cache was out of scope.

```bash
julia --startup-file=no --project=dl benchmarks/transformer.jl [--smoke]
```

## Batch J — fully masked attention

Boolean attention masks now explicitly set blocked key weights to zero after
softmax and normalize the remaining weights before dropout. Previously, masking
every key for a query replaced every score with the same finite sentinel, yielding
uniform attention. Blocked value content entered the output and received training
gradients. A fully blocked query now contributes zero before the output projection
(the projection bias still applies). Other queries retain their attention behavior.

Regression tests cover Boolean masks with 2, 3 and 4 dimensions, independence from
blocked values, zero value gradients, and a mixture of blocked and active queries.
The tests fail 10 of 11 assertions against the saved preceding implementation.
This change covers Boolean masks used by the model's padding and causal helpers.
User-supplied additive masks retain their existing arithmetic semantics.

## Batch K — incremental decoding

Built-in `Seq2SeqTransformer` models now use an inference-only KV cache in
`greedy_decode` and `beam_search_decode`. Set `use_cache=false` to run the
full prefix at every step. Custom decoder implementations still default to
the full-prefix path. Both interfaces accept one source sample at a time.

Each layer projects the encoder memory once per input. The decoder writes
only the new target positions into its self-attention key and value arrays.
For a block of target tokens it applies causal masking inside the block and
can attend to all earlier non-padding keys. The target capacity includes
the BOS input. The final predicted token does not consume a slot until fed
back to the decoder.

Beam search ranks candidate tokens before allocating histories. The first
surviving child of a parent keeps its cache. Siblings copy only the valid
prefix into independent storage, reusing slots from pruned hypotheses.
Branches share read-only encoder projections. For a model width D and L
layers, the main storage is `2*D*L*(S + B*C)` scalars for source length S,
peak number of active beams B and target capacity C, plus masks and temporary
activations. Cache buffers are separate from trainable parameters.

### Streaming example

Run with `julia --startup-file=no --project=dl` from the repository root.

```julia
include("dl/transformer_final.jl")
using .JuliaFunTransformers, Random
Random.seed!(7)
config = TransformerConfig(d_model=16, n_heads=4, n_layers=2, max_len=16)
model = Seq2SeqTransformer(src_vocab_size=15, tgt_vocab_size=13, config=config)
source = [4, 8, 1]
cache = init_decode_cache(model, source; max_len=8)
logits = decode_step!(cache, [model.bos_id, 5, 6])
branch = copy(cache)
left = decode_step!(cache, 7)
right = decode_step!(branch, 9)
@assert isapprox(left, model(source, [2, 5, 6, 7])[:, end, 1]; atol=1e-5)
@assert isapprox(right, model(source, [2, 5, 6, 9])[:, end, 1]; atol=1e-5)
reset_decode_cache!(cache)
decode_step!(cache, model.bos_id)
greedy_decode(model, source; max_new_tokens=8, temperature=0.8, rng=MersenneTwister(7))
```

`decode_step!` returns raw next-token logits. When using this low-level
interface, choose tokens, apply any score filters and stop at EOS in the
caller. `reset_decode_cache!` restarts the target for the same source. Create
a fresh cache after changing the source, device, model weights or training
mode. The high-level generation functions manage the cache internally and
suppress PAD and BOS. They signal an error if no legal continuation or
finished result exists.

### CPU training example

```sh
julia --startup-file=no --project=dl examples/transformer_copy.jl
```

The example enumerates the 64 strings of length three over A–D, shuffles
them with seed 20261212 and splits by whole string into 48 training examples
and 16 held-out examples. A one-layer, four-head, width-32 model trains with
300 Adam updates. In the local Julia 1.12.6 run, training loss fell from
2.5432 to 0.0018 and held-out loss from 2.6156 to 0.5137. Held-out
autoregressive token accuracy was 73.4% including EOS. The model copied
7 of 16 complete sequences correctly. Cached and full-prefix generation
agreed on all 16, including errors such as B D A → B A D. These measurements
apply to the particular split, length and alphabet.

### Decode measurements

Run `OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 julia --startup-file=no --project=dl benchmarks/transformer.jl`.
Append `--smoke` for a small consistency check. The full CPU comparison
uses seed 42, Julia 1.12.6, vocabulary 16,000, width 256, 8 heads, 4 layers,
feed-forward width 1,024 and 32 source tokens. EOS is suppressed for a fixed
workload. Both paths include encoder execution. After two warmups the script
alternates the order of the paths for ten trials and reports medians.
Allocation counts measure total allocated bytes, not peak memory.

| Public decode call | Full prefix | Cached | Speedup | Full prefix bytes | Cached bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy, 48 generated tokens | 302.69 ms | 132.94 ms | 2.28× | 248,740,416 | 20,214,768 |
| Beam width 4, 16 generated tokens | 254.65 ms | 162.38 ms | 1.57× | 159,264,744 | 43,652,232 |

Generated token sequences matched. The largest absolute logit difference on
the greedy path was 3.58e-7 and the beam score difference was 7.20e-6.
Floating-point ordering can affect near-tied decisions. Timings are specific
to the local CPU and workload. GPU execution was not tested.

## Batch L — multiple sources and independent stopping

`greedy_decode_batch` accepts a source matrix with time down the rows and
one input per column. The encoder runs once. Each decoding step uses one
projection across all live hypotheses. Finished columns are removed before
the next step, moving their surviving neighbors' attention heads and padding
masks together. Results are vectors in the original source order. BOS and
any generated EOS are included. The existing `greedy_decode` and
`beam_search_decode` calls still take one source.

The batch sampler accepts one RNG for step-major sampling or a vector of
independent RNGs indexed by original source. With independent streams the
draws for a sample do not depend on other samples finishing early. Floating
point rounding can still affect near-tied scores or sampling thresholds.

```julia
include("dl/transformer_final.jl")
using .JuliaFunTransformers, Random
Random.seed!(204)
cfg = TransformerConfig(d_model=16, n_heads=4, n_layers=2, max_len=8)
model = Seq2SeqTransformer(src_vocab_size=15, tgt_vocab_size=13, config=cfg)
source = [4 8 5; 6 9 7; 1 5 1]
sequences = greedy_decode_batch(model, source; max_new_tokens=6,
    temperature=0.8, top_k=4, rng=MersenneTwister.([11, 22, 33]))
@assert length(sequences) == 3
cache = init_decode_cache(model, source; max_len=6)
prefix = [2 2 2; 5 4 9]
scores = decode_step!(cache, prefix)
@assert size(scores) == (13, 3)
@assert isapprox(scores, model(source, prefix)[:, end, :]; atol=1e-5)
```

The low-level cache shares a target position counter across columns. Pass
an integer matrix of shape `(new_positions, batch)` for a batch of target
prefixes. This returns a vocabulary-by-batch matrix even for one column.
Keep the same batch width for subsequent chunks. The single-source scalar
and vector overloads retain their vector outputs.

### CPU throughput

```sh
OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 julia --startup-file=no --project=dl benchmarks/batch_decode.jl
```

With Julia 1.12.6, seed 204, a 16,000-token vocabulary, width 256, four
layers and eight heads, eight sources of length 32 with varied padding each
generated 24 tokens. Both paths used KV caching and included the encoder.
EOS was suppressed to hold the workload constant. Two warmups preceded ten
timed trials with alternating order. All eight sequences matched. The
largest absolute logit difference over all positions was below 6.56e-7.

| Mode | Median time | Allocated bytes |
| --- | ---: | ---: |
| Eight independent calls | 716.32 ms | 96,403,328 |
| One batched call | 166.99 ms | 90,619,024 |

This was a 4.29× speedup for that local CPU workload. Allocation totals
measure cumulative allocations. The `--smoke` mode checks decisions and
logits on a small model without reporting performance. The separate EOS
test forces five columns to finish at different steps and checks that the
output projection sees batch widths 5, 4, 3, 1 and 1.

### Position encoding

`TransformerConfig(position_gain=2)` doubles the fixed sinusoidal tables for
both encoder and decoder. The default remains 1. The [controlled copy
study](../examples/TRANSFORMER_COPY_STUDY.md) evaluates the two settings on
a fixed split with paired initializations. The result concerns that specific
task. It does not establish a generally preferable gain for other datasets.

## Batch M — multi-source beam search

Use `beam_search_decode_batch` with a source matrix. Each result is a pair
of generated tokens and a length-normalized log probability. The token
vector includes BOS and any generated EOS. Every source has an independent
beam budget and a separate best finished result.

```julia
include("dl/transformer_final.jl")
using .JuliaFunTransformers, Random
Random.seed!(22)
config = TransformerConfig(d_model=16, n_heads=4, n_layers=2, max_len=8)
model = Seq2SeqTransformer(src_vocab_size=15, tgt_vocab_size=13, config=config)
source = [4 8 5; 6 9 7; 1 5 1]
outputs = beam_search_decode_batch(model, source; beam_size=3, max_new_tokens=6)
for i in axes(source, 2)
    tokens, score = outputs[i]
    reference, expected = beam_search_decode(model, source[:, i]; beam_size=3,
                                              max_new_tokens=6, use_cache=false)
    @assert tokens == reference
    @assert isapprox(score, expected; atol=2e-5)
end
```

Live hypotheses from all sources share one decoder projection per step.
Two sets of target buffers allow repeated or reordered parent slots. Source
projections stay in place while the mapping of live columns to sources is
unchanged. Finished sequences never re-enter the decoder. A source can stop
as soon as its best finished score strictly exceeds the upper bound for
every live descendant. That bound assumes all future token probabilities
are one and uses the largest length penalty permitted by the token budget.
Equality does not trigger this optimization. This rule preserves the
selected beam search result, without guaranteeing the globally best string.

The serial and batched paths use the same pruning and scoring logic.
Cumulative log probabilities are held in Float64. An exceptional overflow
in a lower-precision log-softmax triggers a wider calculation. Small beam
widths keep a bounded, stable list of token indices instead of allocating
a full permutation for each prefix. Numerical ordering near ties can still
depend on matrix arithmetic. A custom decoder must support a matrix of
prefixes when called through the batch API.

### Multi-source measurements

Run `JULIA_NUM_THREADS=1 julia --startup-file=no --project=dl benchmarks/beam_decode.jl`.
The comparison uses eight source columns of length 32, beam width 4, 16
generated tokens, length penalty 0.6 and seed 20261212. Both arms use a
fresh cache and include the encoder. The model has width 256, 8 heads, 4
layers, feed-forward width 1,024 and a vocabulary of 16,000. EOS is suppressed
for the fixed-length measurement.

On Julia 1.12.6 with one Julia and one BLAS thread, two warmups per arm
preceded ten alternating measurements. Two runs of the final code gave the
following medians under different background loads.

| Run | Independent calls | Packed batch | Speedup | Serial bytes | Batch bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1660.51 ms | 480.44 ms | 3.46× | 222,627,952 | 220,733,488 |
| 2 | 1257.60 ms | 283.25 ms | 4.44× | 222,630,608 | 220,735,504 |

All token sequences matched in both runs. Maximum absolute score difference
was 1.35e-6. The allocation figures are cumulative bytes. The separate
`--smoke` mode checks agreement without timing. Additional tests exercise
early termination, retention of evicted EOS results, multiple parents,
branch reordering, sparse vocabulary support and exact ties.
