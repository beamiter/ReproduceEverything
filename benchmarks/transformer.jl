# Bounded CPU greedy and beam decoding comparison for the Flux seq2seq Transformer; no
# training or saved data required.
# Run: julia --startup-file=no --project=dl benchmarks/transformer.jl
# Add --smoke for a tiny model or --rotary for rotary-only attention.
# Retain the Batch H last-position reference and compare the two public
# inference modes at fixed output lengths. Results are local observations.
using Random, Statistics, Flux
using LinearAlgebra: BLAS
include(joinpath(@__DIR__, "..", "dl", "transformer_final.jl"))
using .JuliaFunTransformers
const JT = JuliaFunTransformers

# Exact previous implementation (95b6c9a), retained only as a benchmark reference:
# it projects every decoder position and then keeps the last column.
function previous_next_token_logits(model, generated, memory, source_mask)
    decoded = model.decoder(
        generated,
        memory;
        self_mask = JT._target_mask(model, generated),
        memory_mask = source_mask,
    )
    return model.output_projection(decoded)[:, end, 1]
end

# Temperature-0 greedy loop without penalties, shared by both logit functions so
# that only the next-token projection differs between the two measurements.
function greedy_tokens(next_logits::F, model, src, max_new_tokens) where {F}
    Flux.testmode!(model)
    src = reshape(src, :, 1)
    source_mask = JT._source_mask(model, src)
    memory = model.encoder(src; mask = source_mask)
    generated = fill(model.bos_id, 1, 1)
    for _ in 1:max_new_tokens
        scores = Array(next_logits(model, generated, memory, source_mask))
        scores[model.tgt_pad_id] = -Inf
        scores[model.bos_id] = -Inf
        next_token = argmax(scores)
        generated = vcat(generated, fill(next_token, 1, 1))
        next_token == model.eos_id && break
    end
    return vec(generated)
end
previous_greedy(model, src, n) = greedy_tokens(previous_next_token_logits, model, src, n)
current_greedy(model, src, n) = greedy_tokens(JT._next_token_logits, model, src, n)
public_greedy(model, src, n) = greedy_decode(model, src; max_new_tokens = n)
uncached_greedy(model, src, n) = greedy_decode(model, src; max_new_tokens=n, use_cache=false)
beam(model, src, n, cached) =
    beam_search_decode(model, src; max_new_tokens=n, beam_size=4, use_cache=cached)

all(x -> x in ("--smoke","--rotary"), ARGS) || throw(ArgumentError("use --smoke or --rotary"))
const SMOKE = "--smoke" in ARGS
const ROTARY = "--rotary" in ARGS
const VOCAB = SMOKE ? 64 : 16_000
const D_MODEL = SMOKE ? 16 : 256
const HEADS = SMOKE ? 2 : 8
const LAYERS = SMOKE ? 1 : 4
const SOURCE_LENGTH = SMOKE ? 6 : 32
const NEW_TOKENS = SMOKE ? 6 : 48
const BEAM_TOKENS = SMOKE ? 6 : 16
const SEED = 42
const WARMUPS = SMOKE ? 1 : 2
const REPEATS = SMOKE ? 1 : 10

Random.seed!(SEED)
config = TransformerConfig(
    d_model = D_MODEL,
    n_heads = HEADS,
    n_layers = LAYERS,
    d_ff = 4D_MODEL,
    max_len = NEW_TOKENS,
    dropout = 0.0,
    attention_dropout = 0.0,
    rotary = ROTARY,
    position_gain = ROTARY ? 0 : 1,
)
model = Seq2SeqTransformer(src_vocab_size = VOCAB, tgt_vocab_size = VOCAB, config = config)
# Suppress EOS so every run decodes exactly NEW_TOKENS tokens (fixed workload).
model.output_projection.bias[model.eos_id] = -1.0f6
src = rand(MersenneTwister(SEED), 4:VOCAB, SOURCE_LENGTH)

previous_tokens = previous_greedy(model, src, NEW_TOKENS)
current_tokens = current_greedy(model, src, NEW_TOKENS)
public_tokens = public_greedy(model, src, NEW_TOKENS)
@assert length(previous_tokens) == NEW_TOKENS + 1
@assert previous_tokens == current_tokens == public_tokens == uncached_greedy(model, src, NEW_TOKENS)
baseline_beam, baseline_score = beam(model, src, BEAM_TOKENS, false)
cached_beam, cached_score = beam(model, src, BEAM_TOKENS, true)
@assert length(cached_beam) == BEAM_TOKENS + 1
@assert baseline_beam == cached_beam
@assert isapprox(baseline_score, cached_score; atol=2e-5, rtol=1e-5)
# Per-step logits along the decoded path: gemv vs gemm may round differently.
source = reshape(src, :, 1)
source_mask = JT._source_mask(model, source)
memory = model.encoder(source; mask = source_mask)
max_abs_difference = 0.0f0
cache_difference = 0.0f0
cache = init_decode_cache(model, source; max_len=NEW_TOKENS)
for stop in 1:NEW_TOKENS
    generated = reshape(previous_tokens[1:stop], :, 1)
    old = previous_next_token_logits(model, generated, memory, source_mask)
    new = JT._next_token_logits(model, generated, memory, source_mask)
    step_logits = decode_step!(cache, previous_tokens[stop])
    @assert isapprox(old, new; rtol = 1.0e-5)
    @assert all(isapprox.(step_logits, new; atol=1e-5, rtol=1e-5))
    global cache_difference = max(cache_difference, maximum(abs.(step_logits .- new)))
    global max_abs_difference = max(max_abs_difference, maximum(abs.(old .- new)))
end
println("Julia=", VERSION, " threads=", Threads.nthreads(),
        " blas_threads=", BLAS.get_num_threads(), " vocab=", VOCAB,
        " d_model=", D_MODEL, " heads=", HEADS, " layers=", LAYERS, " d_ff=", 4D_MODEL,
        " source_length=", SOURCE_LENGTH, " new_tokens=", NEW_TOKENS, " seed=", SEED,
        " rotary=", ROTARY, " warmups=", WARMUPS, " repeats=", REPEATS, " statistic=median")
println("greedy_tokens_equal=true per_step_logits_rtol=1e-5 max_abs_logit_difference=",
        max_abs_difference)
println("cached_greedy_tokens_equal=true cache_max_abs_logit_difference=", cache_difference,
        " beam_size=4 beam_tokens=", BEAM_TOKENS, " beam_tokens_equal=true beam_score_difference=",
        abs(cached_score - baseline_score))

full_generated = reshape(previous_tokens[1:NEW_TOKENS], :, 1)
for (name, run) in (
    ("previous_step_full_projection", () -> previous_next_token_logits(model, full_generated, memory, source_mask)),
    ("current_step_last_position", () -> JT._next_token_logits(model, full_generated, memory, source_mask)),
    ("previous_greedy_decode", () -> previous_greedy(model, src, NEW_TOKENS)),
    ("current_greedy_decode", () -> current_greedy(model, src, NEW_TOKENS)),
)
    for _ in 1:WARMUPS
        run()
    end
    local timings = [@elapsed run() for _ in 1:REPEATS]
    local bytes = @allocated run()
    println(name, " median_ms=", 1000median(timings), " allocated_bytes=", bytes)
end

# Alternate which mode goes first so background load and warm caches affect
# both paths. Measure allocation separately and keep the full encoder cost.
function compare_modes(name, uncached::F, cached::G) where {F,G}
    for _ in 1:WARMUPS
        uncached()
        cached()
    end
    before, after = Float64[], Float64[]
    for i in 1:REPEATS
        if isodd(i)
            push!(before, @elapsed uncached())
            push!(after, @elapsed cached())
        else
            push!(after, @elapsed cached())
            push!(before, @elapsed uncached())
        end
    end
    before_bytes = @allocated uncached()
    after_bytes = @allocated cached()
    println(name, " uncached_median_ms=", 1000median(before),
            " cached_median_ms=", 1000median(after),
            " speedup=", median(before)/median(after),
            " uncached_bytes=", before_bytes, " cached_bytes=", after_bytes)
end

compare_modes("greedy_decode", () -> uncached_greedy(model, src, NEW_TOKENS),
               () -> public_greedy(model, src, NEW_TOKENS))
compare_modes("beam_decode", () -> beam(model, src, BEAM_TOKENS, false),
               () -> beam(model, src, BEAM_TOKENS, true))
