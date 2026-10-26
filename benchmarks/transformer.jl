# Bounded CPU greedy-decoding comparison for the Flux seq2seq Transformer; no
# training or saved data required.
# Run: julia --startup-file=no --project=dl benchmarks/transformer.jl
# Quick path/semantics check: append --smoke (tiny model, one measurement).
# Measures the Batch H change that projects only the last decoder position to
# vocabulary logits at each decoding step. Results are local timing observations.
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

all(==("--smoke"), ARGS) || throw(ArgumentError("only --smoke is supported"))
const SMOKE = "--smoke" in ARGS
const VOCAB = SMOKE ? 64 : 16_000
const D_MODEL = SMOKE ? 16 : 256
const HEADS = SMOKE ? 2 : 8
const LAYERS = SMOKE ? 1 : 4
const SOURCE_LENGTH = SMOKE ? 6 : 32
const NEW_TOKENS = SMOKE ? 6 : 48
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
)
model = Seq2SeqTransformer(src_vocab_size = VOCAB, tgt_vocab_size = VOCAB, config = config)
# Suppress EOS so every run decodes exactly NEW_TOKENS tokens (fixed workload).
model.output_projection.bias[model.eos_id] = -1.0f6
src = rand(MersenneTwister(SEED), 4:VOCAB, SOURCE_LENGTH)

previous_tokens = previous_greedy(model, src, NEW_TOKENS)
current_tokens = current_greedy(model, src, NEW_TOKENS)
public_tokens = public_greedy(model, src, NEW_TOKENS)
@assert length(previous_tokens) == NEW_TOKENS + 1
@assert previous_tokens == current_tokens == public_tokens
# Per-step logits along the decoded path: gemv vs gemm may round differently.
source = reshape(src, :, 1)
source_mask = JT._source_mask(model, source)
memory = model.encoder(source; mask = source_mask)
max_abs_difference = 0.0f0
for stop in 1:NEW_TOKENS
    generated = reshape(previous_tokens[1:stop], :, 1)
    old = previous_next_token_logits(model, generated, memory, source_mask)
    new = JT._next_token_logits(model, generated, memory, source_mask)
    @assert isapprox(old, new; rtol = 1.0e-5)
    global max_abs_difference = max(max_abs_difference, maximum(abs.(old .- new)))
end
println("Julia=", VERSION, " threads=", Threads.nthreads(),
        " blas_threads=", BLAS.get_num_threads(), " vocab=", VOCAB,
        " d_model=", D_MODEL, " heads=", HEADS, " layers=", LAYERS, " d_ff=", 4D_MODEL,
        " source_length=", SOURCE_LENGTH, " new_tokens=", NEW_TOKENS, " seed=", SEED,
        " warmups=", WARMUPS, " repeats=", REPEATS, " statistic=median")
println("greedy_tokens_equal=true per_step_logits_rtol=1e-5 max_abs_logit_difference=",
        max_abs_difference)

full_generated = reshape(previous_tokens[1:NEW_TOKENS], :, 1)
for (name, run) in (
    ("previous_step_full_projection", () -> previous_next_token_logits(model, full_generated, memory, source_mask)),
    ("current_step_last_position", () -> JT._next_token_logits(model, full_generated, memory, source_mask)),
    ("previous_greedy_decode", () -> previous_greedy(model, src, NEW_TOKENS)),
    ("current_greedy_decode", () -> current_greedy(model, src, NEW_TOKENS)),
    ("public_greedy_decode", () -> public_greedy(model, src, NEW_TOKENS)),
)
    for _ in 1:WARMUPS
        run()
    end
    local timings = [@elapsed run() for _ in 1:REPEATS]
    local bytes = @allocated run()
    println(name, " median_ms=", 1000median(timings), " allocated_bytes=", bytes)
end
