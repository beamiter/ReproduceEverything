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
