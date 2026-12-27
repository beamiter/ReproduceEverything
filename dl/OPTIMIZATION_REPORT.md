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

### Sampling with a large vocabulary

Use `top_k` with a positive temperature to bound the work after scoring.
Both `greedy_decode` and `greedy_decode_batch` use the same [sampler](sampling.jl).
Start Julia at the repository root with `julia --startup-file=no --project=dl`.
The two inputs below use independent random streams.

```julia
include("dl/transformer_final.jl")
using .JuliaFunTransformers, Random
Random.seed!(24)
cfg = TransformerConfig(d_model=32, n_heads=4, n_layers=1, d_ff=64, max_len=8)
model = Seq2SeqTransformer(src_vocab_size=100, tgt_vocab_size=16_384, config=cfg)
source = [4 8; 6 9; 1 5]
sequences = greedy_decode_batch(model, source; max_new_tokens=8,
    temperature=0.83, top_k=32, top_p=0.92, min_p=0.03,
    rng=MersenneTwister.([51, 52]))
```

For common host floating-point vectors and `1 ≤ top_k ≤ min(256, vocab ÷ 4)`,
a min-heap keeps the strongest scaled logits. The lowest token ID wins an
exact tie. Sorting the survivors by ID restores vocabulary order for the
nucleus filter and the cumulative draw. The sampler normalizes just these
candidates and applies top-p before min-p. Each draw still consumes one
Float32 random number, even with a single candidate. The projection and
the scan for the maximum still cover the full vocabulary.

The compact path needs O(k) auxiliary memory and O(V log(k + 1)) worst-case
time for vocabulary size V and cutoff k. Larger cutoffs use vocabulary-sized
buffers. Every positive k below V still limits the candidate count. Set
`top_k=0` to disable this filter. Temperature zero keeps greedy argmax. Floating-point
summation order and exponential evaluation can affect decisions at probability
boundaries. In a comparison with `4e98efd`, 9,072 draws from ordinary,
tied and masked logits matched. This sample does not imply bitwise agreement.

For a boundary example, use 1,024 logits with the first equal to 0 and
the rest equal to -1. Hold the categorical draw at `prevfloat(1f0)`.
With `top_k=10`, `temperature=1/log(9.0)` and `top_p=0.5f0`, the leading
probability lies at the nucleus cutoff. A second case uses `top_k=2`,
`temperature=-1/log(Float64(0.1f0))` and `min_p=0.1f0`. Leave the other
filter disabled in each case. On Julia 1.12.6 with Flux 0.16.10 the
previous implementation drew token 1 and the compact path drew token 2
in both cases. Pin the sampler version for exact sequence replay.

The [standalone checks](test_sampling.jl) use only Julia standard libraries.
Run them from the repository root with
`julia --startup-file=no dl/test_sampling.jl`. They cover stable ties, sparse
support, extreme temperatures, nonfinite logits, the dense fallback and
random stream alignment against a full-vocabulary reference. A second
comparison with the original NNlib implementation matched all 9,072
seeded draws (5,184 compact and 3,888 dense) and the following RNG value.

### Measurements for 32 token draws

Each row compares the sampler from commit `4e98efd` with the compact path.
Tests used Julia 1.12.6, Flux 0.16.10, one Julia thread and one BLAS thread.
The timings are medians of 11 alternating measurements after two warmups
per method on a shared CPU. Bytes refer to cumulative allocation per group
of 32 draws. Timings depend on system load.

| Vocabulary | k | Filters after k | Original ms | Compact ms | Original bytes | Compact bytes |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 16,384 | 32 | top-p, min-p | 233.84 | 13.52 | 59,287,104 | 161,088 |
| 65,536 | 32 | top-p, min-p | 1,162.02 | 58.36 | 237,020,736 | 161,088 |
| 65,536 | 64 | top-p, min-p | 1,038.79 | 60.49 | 237,020,224 | 293,696 |
| 65,536 | 256 | top-p, min-p | 747.79 | 53.21 | 237,019,552 | 1,080,736 |
| 65,536 | 32 | none | 73.20 | 18.64 | 102,776,384 | 70,976 |

Each arm sampled 32 columns of standard normal Float32 logits from
`MersenneTwister(24)`, with tokens 1–3 masked, temperature 0.83 and a separate
`MersenneTwister(51)` for draws. The filters used `top_p=0.92f0` and
`min_p=0.03f0`. All sampled IDs and subsequent RNG checks matched.
These measurements exclude the model and output projection.

A separate cached decoding run included the encoder, cache creation and
output projection. A one-layer model (width 32, four heads, feed-forward
width 64, target vocabulary 16,384) processed four eight-token sources.
EOS was masked to force eight draws per source. The two fixed-length loops
differed only in the sampler. With k = 32 and both filters, median time
fell from 52.97 ms to 8.53 ms and allocated bytes from 63,878,008 to
4,751,992. The resulting sequences agreed with public single-source,
batched and full-prefix generation checks. Compare timings within each
experiment only. The sampler and model runs took place under different
system loads.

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
For numeric masks with hard blocks, see Batch Z below.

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

## Batch P — variable-length batches and stable supervised training

`seq2seq_batch` packs lists of unpadded integer sequences into CPU matrices.
Inputs and targets are separate vocabularies. The source has at least one
content token per sample. The target may be empty. Raw targets exclude PAD,
BOS and EOS. The helper appends target EOS once. A source marker is optional
and must be a separate valid ID in the source vocabulary. Reserved tokens,
invalid IDs, empty batches, model capacity overflow and truncation are errors.

```julia
include("dl/transformer_final.jl")
using .JuliaFunTransformers
using Flux
config = TransformerConfig(d_model=16, n_heads=2, n_layers=1, d_ff=32,
                           dropout=0, max_len=8)
model = Seq2SeqTransformer(src_vocab_size=12, tgt_vocab_size=10, config=config)
batch = seq2seq_batch(model, [[4,5,6],[8]], [[6,5,4],[8]]; source_eos_id=3)
@assert batch.source_lengths == [4,2]
@assert batch.targets == [6 8; 5 3; 4 1; 3 1]
optimizer = Flux.setup(Flux.Adam(0.001f0),model)
loss = train_step!(model,optimizer,batch.source,batch.targets)
@assert isfinite(loss)
```

Set `pad_to=(source_rows,target_rows)` to use fixed widths. Without this
option, each side uses its longest sequence. For teacher forcing, supply the
returned targets unchanged. `supervised_loss` prepends BOS internally.

### Masking and gradients

The cross-entropy calculation now selects non-padding columns before
`logsoftmax`. A masked column of NaN or negative infinities could previously
leave a finite loss but produce a NaN gradient. Omitted positions now receive
zero gradients. With a Dense output layer, `supervised_loss` selects the
corresponding decoder states **before** projecting to the vocabulary. The
ordinary model forward pass still returns full logits. Custom projections
still receive the original three-dimensional hidden states.

Float16 scores are normalized and reduced in Float32. A batch of 65,536
valid labels with four equal scores used to return a NaN loss and zero
gradients. Its loss now agrees with log(4) within 4e-6 relative error.
For finite scores whose differences or sums overflow, a scaled fallback
separates the log partition from weighted score gaps. A test with a finite
forward pass and an infinite derivative verifies that `train_step!` rejects
the update before changing weights or Adam state.

### CPU measurements

Run `julia --startup-file=no --project=dl benchmarks/sequence_loss.jl`
or add `--smoke` for a numerical check. The benchmark compares a dense
projection and masked reduction with the compact path using identical
weights, data and 0.1 label smoothing. It verifies losses and every trainable
gradient, then alternates ten forward/backward measurements, excluding
optimizer work. Julia 1.12.6, Flux 0.16.10, one Julia thread and one BLAS
thread, vocabulary 8,192, width 48, batch 12, source length 24, target
width 48. Two separate runs produced the following medians.

| Active targets | Dense ms | Compact ms | Dense MB | Compact MB |
| --- | ---: | ---: | ---: | ---: |
| 576/576 | 139.03, 241.87 | 116.16, 364.20 | 160.86 | 160.88 |
| 312/576 | 172.36, 252.04 | 133.93, 214.90 | 160.86 | 109.06 |
| 114/576 | 224.96, 236.90 | 69.05, 84.75 | 160.86 | 70.01 |

Maximum absolute gradient discrepancy was below 1.87e-8. The most padded
case ran 2.80–3.26 times faster. The unpadded path saves no vocabulary
columns and had inconsistent timings under shared host load. No GPU
performance claim follows from these measurements.

The [variable-length copy study](../examples/VARIABLE_COPY_STUDY.md)
compares a source marker against padding alone at equal update budgets. It
reports the matched-length and unseen-length results separately. The
default model and generation options remain unchanged.

## Batch R — rotary position encoding

The default `TransformerConfig()` still adds the sinusoidal table at gain 1.
Set `rotary=true` to rotate the projected query and key pairs in each
attention head. Set `position_gain=0` as well to omit the additive signal.
Rotation requires an even head width. The feature adds no trainable weights.

```julia
include("dl/transformer_final.jl")
using .JuliaFunTransformers
config = TransformerConfig(d_model=32, n_heads=4, n_layers=1, d_ff=64,
                           max_len=12, dropout=0., rotary=true, position_gain=0)
model = Seq2SeqTransformer(src_vocab_size=16, tgt_vocab_size=16, config=config)
src = [4 5; 6 7; 3 8; 1 3]
prefix = [2 2; 4 5; 6 7]
cache = init_decode_cache(model,src)
decode_step!(cache,prefix[1:1,:])
scores = decode_step!(cache,prefix[2:3,:])
@assert isapprox(scores,model(src,prefix)[:,end,:]; atol=3e-6,rtol=1e-5)
```

Pair k (zero-based) rotates through angle
`position × 10000^(-2k / head_dim)`. Queries and keys use the positions
of their respective sequences. Their dot product depends on the difference
of the two rotation angles. Values are unchanged. Each stack shares a frozen
head-width table between layers.

Cross-attention keys rotate once when the cache is built. Appending a chunk
rotates only the new self-attention keys, with the old prefix length as
offset. Self- and cross-attention queries use the same target offset.
Resetting the cache starts at zero. Copied beam prefixes already contain
rotated keys and must not be rotated a second time.

The [tests](test_rotary.jl) compare an independent relative-angle formula,
orthogonality and its gradient, single-token and multi-token appends, prefix
copies and resets, greedy and beam outputs, and an Adam update. To check
the existing inference benchmarks with rotary-only positions, use the
following commands. Omit `--rotary` to retain the default encoding.

```sh
julia --startup-file=no --project=dl benchmarks/transformer.jl --smoke --rotary
julia --startup-file=no --project=dl benchmarks/batch_decode.jl --smoke --rotary
julia --startup-file=no --project=dl benchmarks/beam_decode.jl --smoke --rotary
```

The [three-seed study](../examples/ROTARY_COPY_STUDY.md) compared
sinusoidal, rotary and combined positions at equal parameter counts.
Mean exact generation for unseen lengths 7 and 8 was 21.01%, 38.37%
and 34.79% respectively. All three configurations solved the held-out
combinations of lengths 2–6. Results concern this specific copy task.

## Batch X — learned relative attention bias

Set `relative_bias_radius=r` to add an independent learned table of
`(2r+1) × n_heads` logits to each attention block. The default zero
disables the feature. A table starts at zero, preserving the initial
scores and all shared parameter initializations.

```julia
include("dl/transformer_final.jl")
using .JuliaFunTransformers
cfg = TransformerConfig(d_model=48, n_heads=4, n_layers=1, d_ff=96,
                        max_len=14, dropout=0., position_gain=0,
                        relative_bias_radius=4)
model = Seq2SeqTransformer(src_vocab_size=11, tgt_vocab_size=12, config=cfg)
@assert parameter_count(model) == 49416
```

A head adds its entry at `clamp(key - query, -r, r) + r + 1` after scaling
the dot product and before masking. Cached queries include the previous
target prefix length for both self-attention and cross-attention. Keys
retain their original sequence indices. The bias does not modify cached
keys or values. Rotation and additive positions remain separate options.

The [tests](test_relative.jl) check the offset sign, gradient accumulation
in shared buckets, parameter updates and agreement of batched, cached,
chunked and beam decoding. In the [shifted substitution study](../examples/RELATIVE_SHIFT_STUDY.md),
pure relative bias solved 6,889 of 6,912 unseen-length cases. Both rotary
variants reached 6,912 on this particular task. All 45,600 held-out
generations matched the full-prefix sequences.

## Batch Z — hard blocks in additive attention masks

For numeric attention masks, finite entries adjust the logit and `-Inf`
blocks a key. Use the same orientation as Boolean masks. Rows are keys,
columns are queries. A 3-D mask adds a batch axis. A 4-D mask provides
head and batch axes in that order. Singleton axes broadcast as in the
existing padding masks. `combine_masks` continues to accept Booleans only.

The previous additive path passed a column of negative infinities to
softmax. Its output and both input derivatives were NaN. Now each fully
blocked column gets a finite input before normalization and zero weights
afterwards. A fully blocked head contributes zero before output projection.
The projection bias still applies. Finite offsets remain active, including
a common large negative offset. The unmasked and Boolean paths are unchanged.

For Float16, accumulation uses Float32 and the weights convert back to
Float16. If a combined score exceeds `1/sqrt(eps)` in magnitude, the
finite-input calculation scales both terms by a quarter, recovers the
addition residual with TwoSum, and centers each column before restoring
scale. This also handles finite inputs whose sum exceeds the output
range. The numerical checks assume finite input scores and masks containing
finite values or negative infinity.

The first 64 [regression checks](test_additive.jl) failed 60 times on
the previous implementation. The full set of 79 now passes, including
learned relative bias, mixed blocked heads and both derivatives under
broadcasting. For an independent CPU check run the following script.

```sh
julia --startup-file=no --project=dl benchmarks/attention_mask.jl
```

It normalizes only the visible keys in 2,304-bit arithmetic. The derivative
reference uses the softmax Jacobian with the high-precision probabilities
rounded to Float64. Maximum absolute errors on 2,048 columns per type were
as follows on Julia 1.12.6.

| Type | Weight | Score gradient | Mask gradient |
| --- | ---: | ---: | ---: |
| Float16 | 2.44e-4 | 2.45e-4 | 2.45e-4 |
| Float32 | 1.23e-7 | 1.86e-7 | 1.86e-7 |
| Float64 | 2.23e-16 | 3.82e-16 | 3.82e-16 |
