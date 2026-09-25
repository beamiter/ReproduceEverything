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
