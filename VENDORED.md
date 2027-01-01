# Vendored code

Code that is compared with its upstream lives under `mlx_beam/_vendor/<part>/`
with its own license file. Each part is pinned to one upstream commit;
`tools/vendor.toml` holds the coordinates and `tools/vendor_diff.py` checks the
tree against them (every difference must be listed here). Updating a part is its
own commit (`vendor: <part> <old> -> <new>`). Adapted code that is no longer
compared is our own and lies where its task belongs: see
[Adapted code](#adapted-code).

## mlx-lm

| | |
|---|---|
| Upstream | https://github.com/ml-explore/mlx-lm |
| Commit | `3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca` (2026-12-01, "Skip blocking logprob reads when logprobs are not requested (#1950)"; `git describe`: `v0.32.2-26-g3c5fda5`) |
| Upstream version string | none in the tree (setuptools-scm since mlx-lm #1916); `__init__.py` carries the last tag before the commit, 0.32.2 |
| License | MIT, `mlx_beam/_vendor/mlx_lm/LICENSE` |
| Taken | `generate.py`, `generate_utils.py`, `sample_utils.py`, `tokenizer_utils.py`, `utils.py`, `py.typed`, `models/`, `layers/`, `kernels/`, `processors/`, `tool_parsers/`, `chat_templates/` |
| Left out | the other CLIs (`chat`, `server`, `convert`, `manage`, ...; `generate.py` is taken with its `main`), the second server (`server_v2/`), training (`lora`, `tuner/`, `fuse`), `evaluate`, `perplexity`, `benchmark`, `quant/`, `gguf`, `cache_prompt`, examples and docs |
| Next check | monthly against `main`; earlier when one of mlx-lm #990 (native MTP speculative decoding), #1821 (a trimmable `ArraysCache`), #2135 (new cache API), #2140 or #2141 (Qwen4 MoE, then its image input) merges - all five open on 2026-12-05. #1872 left the list: closed without a merge |

Why a commit from `main` and not the 0.32.2 release: the release
(2026-10-16) predates the Qwen3.8-Flash-Next model code (`qwen4_exp`,
mlx-lm #1788, its sparse attention #2112) and the package layout (#2082),
which the engine needs next.

Since mlx-lm #2082 every model is a package (`models/<name>/` with
`config.py`, `layers.py`, `model.py`, `checkpoint.py`), the code the models
share is in `layers/`, and the multimodal wrappers keep the text model under
`model.language_model` with the head and the args on the wrapper. The paths
below are the paths of that layout. The engine reads the text model of
either wrapper layout through `mlx_beam/engine/layout.py`.

`layers/`, `kernels/` and `processors/` are taken because the vendored
files import them: the model files the shared layers and their Metal
kernels, `generate.py` the image processors (its CLI reads images since
mlx-lm #1976). Of `processors/` the engine calls nothing, and pillow is
imported only inside the two calls that read an image
(`Processor.preprocess_image` in `models/muse_spark/processor.py`, the
CLI's `main`).

### Local changes

`import paths` - every Python file, by rule: upstream imports itself by
its top-level name (`from mlx_lm.… import …`,
`importlib.import_module(f"mlx_lm.…")`; since mlx-lm #2082 in nearly
every file). The vendored copy must not: an installed mlx-lm would load
beside it, with two copies of every class and no error. The tree carries
those lines with `mlx_lm.` replaced by `mlx_beam._vendor.mlx_lm.`. The rule is
the `rewrite` list of the part in `tools/vendor.toml`;
`tools/vendor_diff.py` applies it to upstream's text before it compares,
so a line the rule alone changed is no difference and its file is not
listed as modified, and `--export` writes upstream at the pin with the
rule applied. Nothing is aliased in `sys.modules`. The rule asks for the
dot after the name, so the sample code of a model card (`utils.py`,
`from mlx_lm import load, generate`) stays upstream's text; an import
without the dot would stay too, and
`test_no_vendored_file_imports_the_top_level_name` fails on it. Tests:
`tests/test_vendor_mlx_lm.py` (that one,
`test_the_rewrite_rules_reach_every_import_the_tree_must_not_keep`,
`test_import_is_self_contained`).

`quantization of another tool` - `utils.py`, `stated_quantization` and
`quantization_for_mlx`, both taken out of `load_model`, with
`_transform_awq_weights`: what a checkpoint says about its packing, and the MLX
settings for it, can be asked without the weights. The start refuses a format
that is not read before it fetches them. The settings are upstream's; the errors
are not: AWQ or GPTQ at other than 4 bits is named with its bits, where upstream
calls them supported; either with `desc_act` is refused by its config, where
upstream refuses the tensors; and a config without `quant_method`, or of ModelOpt
without `quant_algo`, is a `ValueError`, as is a packed tensor without its
scales. Upstream loads a `quant_method` of `null` unquantized; here it is refused.
A `text_config` of `null` loads, where upstream raises a `TypeError`. Tests:
`tests/test_foreign_quantization.py`,
`test_a_format_the_load_cannot_read_stops_the_start`.

`generation config` - `utils.py`, `load_config`: `generation_config.json` is read
by `mlx_beam.package.read_generation_config`, as the request defaults read it.
Upstream goes on without a file that is no JSON, and so without its end token,
and takes the end token 0 for none. Tests:
`test_a_broken_generation_config_is_not_blamed_on_config_json`,
`test_a_value_without_a_clear_meaning_stops_the_start`,
`test_the_end_token_of_the_generation_config_comes_first`.

`top-p floor` - `sample_utils.py`, `apply_top_p`: the count of dropped
tokens is held under the vocabulary size, so the most likely token always
stays. Upstream compares each token's mass above it with
`top_p * total_mass`; for a top_p under float32's range the product is 0.0,
every token counts as dropped, the threshold is read past the end of the row
and all logits become -inf - the draw then falls on token 0 with a seed and
on any token without one. No token was left at top_p 1e-38 on Metal and at
1e-46 on the CPU (measured 2026-12-05, M4 Pro). Test:
`test_top_p_always_keeps_the_most_likely_token`.

`cache eval` - `generate.py`, `GenerationBatch._step`: every step sends the
state of the cache (`_cache_arrays`) off with its tokens. The per-step cache
assignments are lazy; each step's array references the previous one, and a live
graph keeps one Metal buffer per chaining layer per token. Metal counts
buffers, not bytes: a 48-layer recurrent model died after ~10k generated tokens
(mlx-lm #1332, #1845, #1871). In `async_eval`, not waited for: answers of 32 768
tokens end well with a full, a sliding-window, a recurrent and a quantized cache
(2026-12-24, M5 Ultra, MLX 0.33.0). MLX copies a cache for a write while the step
before still reads it: 0.1 GiB more in a step at 30 000 tokens, and still no
step slower than with the wait. Waiting only before the next step is sent off
copies nothing, but costs 0.2 to 0.35 ms a step (gpt-oss 20B, Devstral 24B). The
two evaluations of the speculative batch do the same. What is left of a forward
when its step returns falls into the wall time of the next one, so
`BatchGenerator` tells the batch when other work ran in between, and whether
something may still be on its way, such as the first step of a prompt
(`GenerationBatch.paused`): the regulator's prices need it. Tests:
`tests/test_cache_eval.py`.

`row limit` - `generate.py`, `BatchGenerator.__init__` and `_next`:
`completion_batch_size` holds as it is set, and a prompt is admitted only while
the rows that decode and those that prefill are fewer. Upstream raises it to
`prefill_batch_size` without a word, and admits prompts beside a batch with one
free row: with 1 and 2, or 2 and 2, up to three rows decoded together. A full
batch gives no turn to a prefill (`scheduler`): nobody could come in, and the
round would answer with nothing, which `batch_generate` takes for the end. Tests:
`test_no_more_rows_than_the_decode_concurrency`,
`test_a_full_batch_decodes_on_beside_prompts_that_wait`.
`buffer pool` - `generate.py`, `BatchGenerator._trim_pool`: the pool of MLX is
cleared by the decode step that finds more in it than the KV cache of the batch
holds, and more than `POOL_FLOOR_PER_ROW` for each row, two at the least. The KV
cache grows into a larger buffer after up to 256 tokens and is copied when its
rows change, and the old buffer stays in the pool. Upstream clears every 512
steps, which leaves several old copies, most of all when a step writes several
tokens. Under speculative decoding a sliding window is built anew in every
cycle; the cycles use those buffers again and again, so they stay while such
cycles run (`GenerationBatch.rebuilt_bytes`, `REBUILD_BUFFERS`). Tests:
`tests/test_buffer_pool.py`.

`close after a refusal` - `generate.py`, `BatchGenerator.close`: it reads the
wired limit with a default. Upstream's `__del__` raises an `AttributeError`
where the constructor raised before it set the limit, as with a batch class
that refuses the model
(`test_a_generator_that_was_refused_ends_without_an_error`).

`decode config` - `generate.py`, `BatchGenerator`: one constructor argument,
`decode_config`, asked before each decode step, with the bytes of the batch's
caches, for the MLX configuration that holds while the step runs
(`mx.config.scoped_update`) and only there. beam sends larger command buffers
with it for the model families and packages that name them
(`engine/decode_buffer.py`).
Tests: `tests/test_decode_buffers.py`.

`scheduler` - `generate.py`, `BatchGenerator._next`, `_prefill_round` and
three constructor arguments (`prefill_slice=512`, `decode_share=0.5`,
`on_step`; the slice gives way to a `prefill pace`, below). Upstream right-pads every
prompt of a prefill batch to the longest slice, runs one uninterruptible call
of `prefill_step_size` width, and gives decoding sequences one token per such
call. Measured on a 27B GDN hybrid (2026-09-13, M4 Pro 64 GB): a 281-token
request next to a 16 860-token prefill waited longer than its 30 s timeout for
the first token. Changes: (1) the width of a prefill call is the shortest
current segment, so nobody is padded; (2) every call is at most
`prefill_slice` tokens wide, so a newcomer waits at most one such call (512 ran
at 125 tok/s against 114 for 2048); (3) while a prefill shares the worker,
decode runs for `decode_share` times the last prefill call's wall time and
hands its tokens back before the next prefill call, which waits for the forward
the last step sent off (`cache eval`) and so has it in its wall time; a burst
also ends when
a row finishes, because its extracted cache is a lazy slice of the batch
buffers until the caller evaluates it, and every further step would copy
the whole batch KV instead of writing in place. (4) The width rule has a
starvation guard: when a row with a whole slice to go was held under a
quarter slice by newcomers in two prefill calls in a row, the next call
admits nobody. A call that admits newcomers and hands only them over (a
prompt restored whole from the prompt cache is ready on arrival) runs no
prefill round; it counts the same way for the rows that were there
before, whatever they have left. Without that count, one such newcomer
per call held a waiting prefill at no progress for as long as they
arrived, and with deferred quantization the waiting rows' cache kept
every one of them alive behind a lazy concatenation. A call that hands
over a row whose own prefill ended does not count: it returns before the
round with or without newcomers. The count is about the rows that went
short in its first call and ends when none of them prefills or waits for
its block any more, so a cancelled row takes it along, also when a row
admitted after it still prefills
(`test_a_cancelled_prefill_takes_its_starvation_count_along`,
`test_a_cancelled_prefill_does_not_pass_its_count_to_a_newer_one`). The
guarded call runs the rows that are there at their common width: a short
row among them sets it, and an image block is never cut (`block width`
below). Measured with one decode step per prefill call, waits in prefill
calls from a newcomer's arrival to its first token, the same at prompt
concurrency 2, 3, 4 and 8 (2026-12-06, M4 Pro 64 GB, mlx 0.32.5; counted
in prefill calls, longer decode bursts give the same numbers): a
600-token prompt under one 8-token newcomer per call has its first token
at call 94 instead of 308 without the guard, and a newcomer waits at most
4 prefill calls instead of 3 while the long prompt prefills (5 beside its
last, narrow slice either way)
(`test_a_trickle_of_short_prompts_cannot_starve_a_long_prefill`); a
200-token prompt under one ready newcomer per call has it at call 21
instead of none in 400, and a ready newcomer waits at most 2 prefill calls
instead of 1
(`test_rows_ready_on_arrival_cannot_starve_a_prefill`). With both kinds in
turn at prompt concurrency 3 or more (two 8-token newcomers and a ready
one, or a ready one and an 8-token one), a ready row's handover counts
while a short newcomer still waits for its round: the guarded call then
runs at the short row's width, and the call after it hands that row over
and runs nothing. A ready newcomer then waits up to 3 prefill calls
instead of 1; the longest wait of a short one stays as without the guard
(up to 7 and 4), and the long prompt gets a call in every third prefill
call (`test_mixed_newcomers_keep_the_long_prompt_going_at_a_bounded_cost`).
Measured on a 3B model with 40 layers and 8-bit KV, five clients that repeat one
short prompt against an empty store (2026-12-06, M4 Pro 64 GB, mlx
0.32.5): without the count, active memory grew by 36 MiB/s, about 400
Metal buffers per request, and the worker died at Metal's limit of
499000 buffers after 1240 requests and 105 s; with it, no death in a
60-s window of 1742 requests, active memory 57.0 MiB above its start, and
on a 24B model with 40 layers no death in 3901 requests, active memory
70.7 MiB above its start
(`test_a_waiting_prefill_does_not_keep_the_rows_handed_over_beside_it`).
The guarded calls that ran are `starved_calls`, reported by the engine's
health as `prefill_starved_calls`; a guarded call the valve holds back is
not counted (`test_a_guarded_call_the_valve_holds_back_is_not_counted`),
and a row keeps its count while it waits for its block
(`test_a_parked_row_keeps_its_starvation_count`). (5) While rows wait for
their image block to fit (`parking` below), or the last round was a block
stall, no newcomer is admitted: a newcomer would push the waiting rows
behind itself again, for as long as newcomers arrive. Alone, a prompt sees
upstream's chunking at slice width; greedy output is byte-identical
(`test_prefill_slice_keeps_output`, and the greedy replay against an unpatched
worker on the 27B). (6) `on_step` is called with the responses of each
decode step before the next step runs: a burst returns several steps at
once, and the engine's reasoning budget must see a token before the step
after it. Tests: `test_batch_matches_solo_on_hybrid`,
`test_scheduler_alternates_under_sharing`; for `on_step`
`tests/test_thinking.py`
(`test_engine_forces_the_close_and_reports_the_flags`).

`tiled SDPA` - `layers/attention.py`, `scaled_dot_product_attention`: with a
quantized cache, the tiled attention of `mlx_beam/mlx_kernels/fused_quant_sdpa.py`
([Adapted code](#adapted-code)) runs whenever it supports the shape (4/8 bit, group 32/64/128, fp16/bf16 queries, causal or
no mask, a prefill's worth of query tokens - the threshold is that file's);
the stock path stays for everything else.

`packed K/V without a cache` - `layers/attention.py`,
`scaled_dot_product_attention` and `_packed_layout`: a layer that shares another layer's cache (Gemma 4's
KV-shared layers) receives that cache's packed `(packed, scales, biases)`
triple with no cache of its own, and the dispatch keyed on `cache.bits` sent
it down the stock path, which cannot take a triple. Bits and group size are
now read off the packed shapes when the cache does not carry them. And
`models/plamo2/layers.py` (`Attention`) calls that function instead of
`mx.fast.scaled_dot_product_attention` directly, so its attention layers
take a quantized cache like every other model's. Tests:
`test_quantized_kv_on_kv_sharing_and_direct_sdpa_models` (Gemma 4 with and
without shared layers, PLaMo-2; 8-bit within 0.1 logprob of the plain run).

`unused ids` - `models/phi3small/model.py`, `Model`: the ids that stand for no
token are a mask over the vocabulary, as in the authors' code. Upstream writes
`-inf` by id. MLX checks no bounds, so with a vocabulary that ends before the
last of the ids the write goes into the next row or behind the buffer, which can
end the process. Test: `test_unused_ids_take_no_logit_but_their_own`.

`handover` - `generate.py`, `PromptProcessingBatch.generate`: before the
generation batch is built, a cache that offers `quantized()` is replaced by
what it returns. That is how the engine keeps a quantized layer at model
precision through the prefill and quantizes it once, at the move to
decoding. `generate_step` quantizes with `maybe_quantize_kv_cache` after
each prefill chunk once the cache offset reaches `quantized_kv_start`
(default 5000); with that start at the prompt's end it computes exactly
what the engine's exact mode computes, and the batch path had no place
for any of it. The cache classes live in `mlx_beam/engine/kv.py`; a
prefix restored from the prompt store keeps its original codes across the
round trip. Tests: `tests/test_kv_prefill.py` (exact mode matches
`generate_step` with `quantized_kv_start = len(prompt) - 1` to the bit at
8 and 4 bit, for one and for several prefill chunks; a cancelled prefill
is stored quantized).

`blocks of each row` - `models/minimax_m3_vl/layers.py`,
`Attention._block_mask`: the blocks of keys that the indexer picks from start at
the first token of each row. Upstream and the authors' code in Transformers cut
them over the slots of the cache, so the padding of a batch moves them, and a
request beside a longer one reads other keys than alone. The scores of a row are
turned by the part of its padding that does not fill a block; for a wide call,
which has more scores than the indexer's keys have values, the keys are. A block
of padding does not count as a local one. One row has no padding and runs as
upstream's. Tests: `tests/test_blocks_of_each_row.py`.

`keys of an indexer` - `models/qwen4_exp/layers.py` and
`models/minimax_m3_vl/layers.py`, `Attention.kv_part`: the part of the layer's
`CacheList` that has the attention's keys and values, which the engine quantizes
for `--kv-bits`; the keys of the indexer stay, they decide which tokens are
read. A `CacheList` whose attention does not say it is refused. `Attention.unpacks` (Qwen4)
is the most tokens that a query of one row unpacks. `CacheList.quantized`
(`models/cache.py`) makes the handover for each part. Qwen4
(`Attention._attend`, `_sparse_attention`) unpacks the picked rows alone where
a call picks fewer than the cache has, else the whole cache
(`layers/attention.py`, `unpacked`), and computes as from a full-precision
cache; upstream reads all keys of a quantized cache under a mask. MiniMax M3
has a mask for each query head, which
`quantized_scaled_dot_product_attention` takes beside one for all heads.
Tests: `tests/test_kv_beside_an_indexer.py`.

`prefill valve` - `generate.py`, `BatchGenerator`: one constructor
argument, `prefill_valve`, an object asked before every prefill call for
the width the call may have (`width(tokens)`: the width, or None for no
call this round), asked what it would answer for a call the scheduler may
not make (`peek(tokens, beside)`: the same answer with `beside` more bytes
held, nothing counted and nothing recorded - the call of several rows grown
over an image block, `block width` below, and the call with the next prompts in
it), asked whether a call that cannot be cut may run (`fits(tokens)`: one row at
its image block; it may give MLX's buffers back before it says no), told
the call's width right before it runs (`begin(tokens)`: the padded width
times the rows, which is what the call costs) and afterwards
(`observe(tokens)`), told before each of these how many tokens the cache holds
before the call (`context`, the longest row's times the rows), over how many rows it
goes (`batch_rows`) and what the buffers of the caches take new in a call of so many
tokens (`grows`, a function from `_growth`: a buffer without room is copied into a
longer one, in steps of 256 tokens, and both are there for a moment; all three set in
`_tell_valve`), asked how many calls it has measured (`samples`, for the reason in
`last_prefill`), what a call would take (`takes(tokens)`) and how
many caches have room (`make_room(sizes)`, next entry), and asked to hold a
round's answers to one reading of memory (`round()`: a context the scheduler opens before the queries that
bring a waiting row back and closes with the round; `parking` below). The
engine hands in `mlx_beam.engine.valve.PrefillValve`, which estimates the
call's peak from the calls measured on this machine and holds it
under min(recommended working set, held + pool + free), cutting the width or
stalling the round instead of letting Metal fail. `stalled_calls` counts
the rounds held back; `stall_streak` counts them in a row and is reset by
a prefill call that ran, not by the valve's answer. After a round held back
the caller can hold the next one (`hold_prefill(seconds)`): the rows that
decode go on meanwhile, two steps at the least so that the regulator can
price one, and a row that ends or is removed ends the wait. Until a call ran or
a row left, no prompt of the queue is asked to join the one held back. With the argument
left out no call is held back. Tests: `tests/test_valve.py`,
`tests/test_held_prompt.py`.

`prefill scope` - `generate.py`, `BatchGenerator._prefill_round` and
`_scope_of`: one constructor argument, `prefill_scope`, a function that gives a
context for each prefill call and is called right before it. It gets, for each row,
the tokens before the call, those of the call, and as many of those that follow in
the prefill as the widest call reads. The engine reads the rows of an n-gram table on disk in it
(`engine/ngram_table.py`): those of the call at once, those of the next call while
this one runs. With the argument left out nothing is called. Tests:
`tests/test_qwen4_ngram.py` (`test_a_prompt_is_read_from_disk_beside_the_worker`).

`late rows` - `generate.py`, `GenerationBatch.late_rows` and `_step`;
`models/qwen4_exp/layers.py`, `PLELayer.__call__` and `NGramEmbedding.__call__`: a
batch class may name an object that is told (`fed()`) after each step is sent off. The
engine names the n-gram table on disk: a kernel in the step waits for the rows, and
the thread that reads them needs Python's lock, which the loop would keep while it
builds the next step. The layer hands its input to the embedding, so that the kernel
waits behind the layers before it (`engine/late_rows.py`,
`mlx_kernels/wait_for_host.py`). Without such an object nothing is called, and the
table in memory does not read the argument. Tests: `tests/test_late_rows.py`.

`prefill pace` - `generate.py`, `BatchGenerator._widest_call`: one constructor
argument, `prefill_pace`, an object asked for the width of a prefill call in
place of `prefill_slice` (`width(rows, context, is_alone)`: tokens for each row,
from the rows of the call, the tokens before it of the longest row, and whether
nobody decodes beside it) and told how long the call took
(`observe(tokens, context, seconds)`: the padded width times the rows, the tokens
of the longest row after it). `prefill_step_size` still limits the width, then
the valve cuts it. A prompt that waits for its place does not make the calls
smaller: all that can come in are in before a call, and the rest wait for prompts to
end, which small calls only delay. The call of the starvation guard is the exception,
since it keeps prompts out that could come in. A call that also copies caches is not told of,
as for the valve. The starvation guard of `scheduler` goes on by `prefill_slice`
where the pace is above it: a call can be as wide as a whole prompt, and no row
would have a whole one to go. The engine hands in
`mlx_beam.engine.pace.PrefillPace` for `--prefill-slice auto`; with that argument
left out the widths are those of the slice. `last_prefill` names the tokens, the rows
and the limit of the last call, for the engine's health. `_next_call` says for every
question about the next call which rows read and how wide it may be; it asks the valve
first, so that the buffers of rows that come in have no room for a width it cuts.
Tests: `tests/test_prefill_pace.py`,
`test_the_buffers_of_a_follow_up_are_no_longer_than_the_call_that_fits`.

`caches of rows that join or leave` - `generate.py`, `_own_buffers`,
`_put_together`, `_part`, `_room_to_join`, `_next_call`: the caches of all rows
of a prompt batch lie in one buffer a layer. Upstream copies them in the next
model call, all layers at once: beside a long row that takes gigabytes for a call
of a few tokens, and until then the memory of a row that left is not free. Where
the valve has room for that, it stays so, since the copy costs no time beside the
call. Else the caches are copied before the call, as many layers at a time as have
room (`make_room(sizes)`), so that their old buffers are free before the next are
copied. They get room for the next call and no more. Rows that come in wait where
not one layer has room: the prompt cache can hold the old buffers too, and then an
entry has to go. Where rows only parted, one layer is copied in any case, since the
memory of the row that left is free after that alone. Only as many prompts come
in as fit for the next call. Where the caches grow until there is no room for all,
the engine takes a row out to start again, and `is_closed` keeps every prompt out
until the rows that are here are read, those that wait at an image block included.
A call that copies says nothing about the price of a token, so
`observe` is not told of it. While rows that came in wait for their copy
(`rows_waiting`), `remove` hands out no cache of the prompt batch: that would
make the copy. The buffers of a row that leaves then go only with those rows, so
the engine has them come in again. The valve is asked for what a layer takes
with all rows, for that is computed first. The free memory is read again once for all
layers that are copied one after the other (`round()`). Tests:
`tests/test_valve.py`,
`test_rows_that_part_at_a_block_hold_only_their_own_buffers`.

`late start` - `generate.py`, `BatchGenerator._come_in`, `PromptStart`: one
constructor argument, `start_of`. A prompt inserted with an empty cache list waits
without one. Each time it could come in, `start_of(uid)` gives what it goes on
from: its cache, the tokens in it and the segments left to read. When there is no
room for it, it gives all that back and waits on; when it comes in, `begin` is
called, and the engine counts the lookup. Until then it stands in the queue, where
the engine counts it as waiting. Upstream takes the cache at the
insert: a prompt that waits then never gets what others leave in the prompt cache
in the meantime, and holds the memory of an entry that was to go for want of room.
`start_of` returns None, or `begin` False, for a prompt that cannot start: it goes,
and the next one comes in. A prompt inserted with a cache keeps it, as upstream.
Tests: `tests/test_waiting_prompts.py`.

`decode gate` - `generate.py`, `BatchGenerator`, `_gated_step`, `beside`, `_may_decode`,
`settle`, `_copy_layers`; `PromptProcessingBatch.quantize`; `GenerationBatch.widest_step`,
`cycles`: one constructor argument, `decode_gate`, an object asked before every decode
step whether it has room (`opens(bytes, rows, may_draft, rebuilt)`: what the buffers of the
caches take new in it, by `_growth`, which counts sliding windows for a gate only, the rows,
whether the step may draft, and the caches that one with drafts builds anew
(`window_bytes`); one that may and has none goes without drafts where that has
room, and none drafts while the gate's `is_last` is set). What such a step unpacks of
quantized caches beside an indexer (`unpacked_bytes`, by `Attention.unpacks`) is set on the
gate as `unpacks` before it is asked. Right before a prefill call the
valve is asked whether what the call takes is free by now (`has_way`): where it is not the
round stalls, and nothing of a prompt is taken yet. The gate is told when the
step begins and ends (`begin_step()`, `end_step(is_price, has_drafted)`: the first is False
where rows came to others or left them and the step copied caches), and asked before
prompts that are read
come into the decode batch, also an empty one, whose caches are padded to one length and
which writes their first token (`joins(bytes, rows)`). Where a step has no room the round
ends there and `decode_held` is set: the caller makes room. Prompts that have none wait as
they are (`join_held`), and no other comes in meanwhile; where nobody decodes the round
stalls. With a gate, and where there is no room for the copies of all layers at once, the
caches of rows that come or go are copied some layers at a time, and quantized so for
decoding; where not even one layer has room, buffer by buffer, and the gate is told of each
(`make_way(bytes)`). The valve is asked for what lies there while they are copied, padded
and joined rows beside each other: of all in one go (`_takes_in_one_go`) and of one layer
(`LAYER_TAKES`), not for the size of the joined ones. `holds_prompts`
keeps every prompt out for as long as the caller has it set, but those at the head
of the queue whose uids are in `returning`: answers that paused. The engine hands in
`mlx_beam.engine.memory.MemoryLimit` under `--max-memory-bytes`; with the argument
left out nothing is asked. `note_row` is called after the first call of the warm-up: what
the cache of a row takes (`row_bytes`) counts for prompts that begin from then on. Under a
gate rows are read ahead (late rows) for no wider a
call than had room. Tests: `tests/test_memory_limit.py`,
`tests/test_pause.py`.

`marker families` - `tokenizer_utils.py`, `_infer_thinking`,
`_infer_structural_markers`, `_infer_tool_parser`, `load`,
`TokenizerWrapper`: two
families next to upstream's think pairs, Gemma's channels and xtml.
Harmony (gpt-oss: `<|channel|>` opens a label up to `<|message|>`, `analysis`
is the reasoning, `final` the answer, a `commentary` with a `to=functions.*`
recipient a tool call; the recipient may also precede the channel, so ` to=`
opens a label as well) and Muse (ATEM: ` to=` after `<|start|>assistant`
names the recipient - `self` reasons, a tool's name calls it, none, `user`
and `commentary` answer).
The markers of the three families are data in `mlx_beam/families/`, found by
the control tokens of the vocabulary, and the wrapper hands them out as
`think_markers`: the family's name, every opener, what the label says and
whether the tool call comes through it. Beside them it has the close a budget
forces as tokens (`think_close_tokens`: the end marker plus the answer's
opener, since neither family closes the block on its own; with tools on offer
the budget forces the recipe's `close_before_recipient` in its place) and the
parser's name (`tool_parser_type`). Two
parsers of ours in `tool_parsers/`: `harmony.py`
(JSON body after the header; the tool is the one the header has as its
recipient) and `atem.py` (the `<atem:invoke>` block,
values typed by the tool's schema). Routing by label is in
`mlx_beam/api/text.py`. The wrapper makes a recipe's edits to the authors'
chat template (`families/gpt_oss.py` and `families/gemma4.py` say why) and has
the active ones as `template_edits`; a template that the caller gives
(`keep_template`) stays as it is. Tests: `tests/test_families.py` against the models'
own chat templates (`tests/fixtures/gpt-oss-20b/`,
`tests/fixtures/muse-glimmer-30b/`,
`tests/fixtures/muse-glimmer-1.5-30b/`). Upstream has a parser of
its own for the `<atem:invoke>` block since mlx-lm #1976
(`tool_parsers/muse_spark.py`), which opens a call at the block and not at
the recipient; here it reads the block with `atem.py` (`typed parameter`
below).
`_infer_tool_parser` asks for `atem` first, so a template never selects
upstream's. The inference comes last, though: a checkpoint's
`tokenizer_config.json` can name `muse_spark` (upstream's loader writes
the name it inferred into a conversion, mlx-lm 0.32.2 and later), and so
does the `muse_spark` model package in its `TOKENIZER_DEFAULTS`
(`models/muse_spark/config.py`). `load` therefore gives `atem` to a
tokenizer with the Muse vocabulary whichever way that name came;
upstream's parser is left to a tokenizer of another vocabulary that names
it. Test: `test_a_muse_vocabulary_parses_its_calls_with_atem`. Upstream's
`[THINK]` pair (mlx-lm #1974) is a `think` family like the other pairs.

`layer hook` - `models/qwen3_5/model.py`, `Qwen3_5TextModel.__call__`;
`models/qwen3/model.py`, `Qwen3Model.__call__`; `models/qwen3_moe/model.py`,
`Qwen3MoeModel.__call__`: one keyword argument, `layer_hook`, a callable
applied to the hidden states before every decoder layer, index first -
the layer's index in the whole model, `start_idx` added where the model
is pipeline-sharded. The engine's prefill hands in what a vision frontend
adds at the image positions ahead of certain layers (DeepStack: the
Qwen3-VL tower's intermediate features ahead of layers 1 to 3 - on
Qwen3-VL's own text models `qwen3`/`qwen3_moe` as much as on Qwen3.5's -
and Granite Vision's projected features ahead of its target layers); with
the argument left out the loop is upstream's. The text models already
took `input_embeddings` upstream; that is how the image features enter
at the placeholder positions. Tests: `tests/test_vision_core.py` (Qwen3.5,
and Qwen3-VL's wrapper over `qwen3` and over `qwen3_moe`:
`test_qwen3_vl_wrapper_takes_deepstack_extras`).

`input embeddings` - `models/muse_glimmer/model.py`,
`MuseGlimmerTextModel` and `Model.__call__`: one keyword argument,
`input_embeddings`, standing in for `embed_inputs(ids)` (the token
embeddings after the model's scaleless RMSNorm; that method of
`MuseGlimmerTextModel` is new too, so the engine's prefill can build the
text positions the same way); `models/granite/model.py`, `GraniteModel`
and `Model`: `input_embeddings` (standing in for `embed_tokens(ids)`, the
multiplier still applies) and `layer_hook` as on Qwen3.5, for Granite
Vision; `models/granitemoehybrid/model.py`, `GraniteMoeHybridModel` and
`Model`: the same two, the Mamba-2 hybrid being the text model Granite
Vision 4.1 ships with. Upstream's Qwen3.5, Mistral 3 and Gemma 4 text
models took `input_embeddings` already, so those files carry no change
for it. Tests: `tests/test_vision_core.py` (the engine path against a
direct forward per text model); the towers themselves in
`packages/mlx-beam-vision/tests`.

`image blocks` - `layers/attention.py`, `with_image_blocks`;
`models/gemma4_text/config.py`, `ModelArgs.use_bidirectional_attention`;
`models/gemma4_text/model.py`, `Gemma4TextModel._make_masks` and
`__call__`, `Model.__call__`; `models/gemma4/model.py`, `Model.__call__`:
one keyword argument, `block_ids` (B, N), the block of every query position
and -1 for text. On a model whose text config says
`use_bidirectional_attention: "vision"` (Gemma 4 12B, 26B-A4B and
31B) a sliding layer's mask becomes transformers'
AND(window, OR(causal, same block)) - an image's tokens attend to each
other both ways; the full layers stay causal, as upstream's
`create_masks_for_vision_model` has it. A key before the chunk belongs to
no block: the engine prefills a block whole (`PrimingPromptBatch`,
`block_widths`). Tests: `tests/test_vision_core.py`
(`test_a_block_span_is_prefilled_whole_with_the_model_s_block_ids`), and
for the wrapper `tests/test_layout.py`
(`test_the_gemma4_wrapper_hands_the_block_ids_to_its_text_model`).

`block width` - `generate.py`, `BatchGenerator._prefill_round`: the valve
decides
the width of a prefill call first (shortest segment, step, slice or pace, then
`width()`, asked for no more than up to the next block's start); only then do
the block rules apply, through the prompt
batch's `block_widths`: the call is cut back to the first block start a
row would reach into, and the cut width grows to the end of every block a
row then stands in - the fixpoint over all rows, since one row's growth
can reach into a block of a row visited before it. A grown call runs only
when the valve has room for it (`peek`, for one row `fits`, `prefill valve`
above); otherwise
the rows that force the growth - rows standing at a block start whose
block is longer than the cut width - wait (`parking` below) and the rest
run at the cut width. The valve after the block rules would narrow the
call again and cut a block. Rows with less left than the call are
right-padded for it, as upstream pads every call. Tests:
`tests/test_vision_core.py` (`test_block_width_is_a_fixpoint_in_any_row_order`,
`test_a_block_that_does_not_fit_stalls_instead_of_passing_the_valve`,
`test_a_row_at_a_block_start_is_not_cut_by_the_valve`,
`test_unequal_prefill_rows_with_spans_are_right_padded`).

`prefill progress` - `generate.py`, `BatchGenerator._prefill_round`: a
row's progress advances by the tokens it handed to the call, not by the call's
width. A row right-padded for a call over another row's block reported
the call's width and the engine filed its checkpoint under a position the
row had never reached; a later prefix hit then assembled states of
different positions. Test: `tests/test_vision_core.py`
(`test_a_padded_row_files_its_checkpoint_at_its_own_position`).

`parking` - `generate.py`, `BatchGenerator`: a fourth place for a row
beside the backlog, the prompt batch and the generation batch. A row whose
image block does not fit beside the others under the valve's ceiling
leaves the prompt batch for the lot (`_parked`, a list of batches of one row,
with their `_currently_processing` entries beside it: in one buffer every row
would take what the longest takes) and comes back (`extend`) when
nothing else prefills - the prompt batch is empty, or holds only the row a
block stall left there. The lot is a queue in arrival order: its head
comes back as soon as it fits alone, asked with `peek` what the round asks
`width()`: a width for the row's own call, and room for its block whole
when it stands at one; while it does not, the first row behind it that
fits passes it, and the head keeps its place. The queries and the round's
`width()` answer from one reading of what is held (`PrefillValve.round`,
opened before the queries and closed with the round): a row a query saw
room for runs that round. Read anew, memory another thread took between
the query and the width would stall it, and a rise in step with the
queries would stall it, uncounted, for ever. A row alone in the prompt
batch whose block still finds no room is a block stall (`BlockStall`: the
row, the tokens the call must hold whole for it, whether it heads the
queue, whether the round counts, whether its block is what found no room;
a row alone on the valve while others wait, or one whose block fits while
its call does not, is held and counted towards the refusal the same way,
but refused with the valve's message and left out of `block_stalls`): the
round counts `stalled_calls` and `stall_streak` like a valve stall,
`block_stalls` as well, and the engine relieves it as it relieves a valve
stall (store eviction, waiting while something decodes, and after the stall
rounds a row that starts again, or the refusal of one that is alone) - but only
rounds in which the stall row heads the queue and
no query saw room count towards the refusal; any other stall row joins the
back of the queue the next round. Admission pauses while the lot holds
rows or the last round was a block stall (`scheduler`, rule 5). When all
rows of a call force the growth, the first in batch order that fits alone
runs alone and the others park; when none fits, the first stays alone: a
block stall. A finished prompt is handed over before a row is brought
back. The lot's rows are known to `_find_uids` (stage 3), `extract_cache`,
`remove` and `prompt_cache_nbytes`; a batch in the lot is never
prefilled itself (`_copy` carries the base class's fields only), rows
return into the prompt batch through `extend`. Counted for /health:
`block_stalls`, `parked_rows`, and the rows parked now. Tests:
`tests/test_vision_core.py` (`test_a_parked_row_comes_back_intact`,
`test_the_round_decides_from_the_reading_its_queries_answered_from`, the
block stall tests).

`emptied batch` - `generate.py`, `GenerationBatch.filter`: an emptied
batch drops its current tokens and logprobs; upstream keeps them, and
`extend()` concatenates every later batch onto them (a verify cycle takes
the next tokens and never replaces the current ones), which held the
arrays of every emptied batch alive. Tests: `tests/test_vendor_mlx_lm.py`
(`test_an_emptied_batch_keeps_no_current_tokens`).

`quantized HF names` - `models/granitemoehybrid/checkpoint.py`, `sanitize`: a dense
checkpoint quantized under the HF names (mlx-vlm's conversions, the
Granite Vision 8-bit packs) carries `shared_mlp.input_linear.{scales,biases}`
and a quantized `lm_head` beside the weights; upstream renames the weight
alone and the load fails with "parameters not in model". All three
tensors of a projection are split and renamed, and the head's three are
dropped under tied embeddings. Upstream's own conversions save under the
renamed keys already, which is why it never sees this. Tests:
`tests/test_model_classes.py`
(`test_a_dense_granite_quantized_under_hf_names_loads`).

`marker tokens` - `tokenizer_utils.py`, `TokenizerWrapper.marker_tokens`: the
control tokens the markers are written with, by id, from the tokenizer's added and
special tokens. `mlx_beam/api/text.py` reads a marker where that token stands and
the same text from ordinary tokens as text, as vLLM's parsers do ("the model
quoting it"); upstream matches the text. Test: `tests/test_markers_in_text.py`
(`test_the_text_of_a_marker_from_ordinary_tokens_is_text`).

`opener token forms` - `tokenizer_utils.py`, `TokenizerWrapper`: the
reasoning label's token form is read from the encoding of opener plus
label, not of the label alone; where the vocabulary merges the two
(Muse: ` to=self` is ` to`, `=self`) the opener's token form becomes the
pair and no label follows. Tests: `tests/test_families.py`
(`test_muse_opener_tokens_follow_the_vocabulary`).

`latent attention` - `layers/latent_attention.py` (ours, no upstream file),
called by the `layers.py` of `bailing_hybrid`, `bailing_moe_v3`,
`deepseek_v3`, `deepseek_v32`, `glm4_moe_lite`, `glm_moe_dsa`, `kimi_k3`,
`kimi_linear`, `longcat_flash` and `mistral4` (under `models/`): in latent
attention (MLA) all heads share one key and value per token. Upstream writes
the same lines in every one of these files, and for one token it asks MLX for
one query per head. MLX then reads the shared keys once per head as soon as
the batch has a second row (`Matmul::eval_gpu` in MLX 0.33.0 joins the heads
into one product only for a single row). The block computes the same sum with
the heads as query positions, and for a batch it sums the values in blocks of
keys. Up to a latent width of 256, where MLX has a kernel with scores in float32,
and for few keys (`FEW_READS`, `FEW_KEYS`), where MLX is about as fast or faster,
it calls `scaled_dot_product_attention` as upstream does. The keys of all rows
count, so a row that joins or leaves can change which way computes the others, and
their last bits with it. So can the padding of a row, which moves its keys over the
blocks. For several tokens at once upstream expands the latent into keys and values
of each head, computes the scores of the position apart and hands them to MLX as a
mask, a matrix of all heads, tokens and keys. The block does so only where neither
of these is better. First, up to 64 tokens (`FEW_TOKENS`) and from 1,024 keys on,
each head and token is a row of one product with the shared keys, its scores in
float32, and its sum too but for float16; nothing is expanded. Second, where the content and the position
together are as wide as the values (192 and 64 against 256 in GLM-4.7-Flash and GLM
DSA, 64 and 64 against 128 in Mistral 4), they go side by side in one call as the
authors compute them (`mistral4` did so in its own file), and MLX's kernels for that
need no such matrix. The kernel of width 256 is forced: by itself MLX 0.33.0 takes it
only from 512 tokens on, and only on GPUs with Neural Accelerators
(`ScaledDotProductAttention::use_fallback`). It pays from 256 tokens on, so for this
width the first way goes up to 255. For more than 8 tokens MLX has no kernel with
keys wider than the values (128 and 64 against 128 in the other packages).
`sparse_attention` stays as it is.
`deepseek_v2`, `minicpm3` and `youtu_llm` cache keys and values of each head, so
they share nothing. Tests: `tests/test_latent_attention.py`
(every package against the computation of the authors' code, its steps against
one pass, the error in half precision, and that every package with this
attention calls the block).

`multimodal positions` - `models/mrope.py` (ours, no upstream file);
`models/qwen3_next/layers.py`, `models/qwen3/layers.py`,
`models/qwen3_moe/layers.py` (the attention and the decoder layers);
`models/qwen3/model.py`, `models/qwen3_moe/model.py` (the models);
`models/qwen3_5/layers.py` (`DecoderLayer`), `models/qwen3_5/model.py`
(`Qwen3_5TextModel`, `Model`) and `models/qwen3_vl/model.py` (`Model`;
upstream's one wrapper for the dense and the MoE text model since mlx-lm
#2082): the text models of Qwen's vision families rotate every token with three positions
(time, height, width; `mrope_section` in the config, interleaved layout),
which upstream reads for text only through the cache offset. The
attention takes `position_ids` (3, B, L) and rotates by them
(`mrope.apply_mrope`, the fast kernel's pairing, so text positions give
its numbers), or `rope_offset` (B,), the per-row shift the decode
continues with after a prompt whose images took fewer positions than
tokens. Neither given: upstream's path. The engine hands them in from
`GenerationRequest.positions` / `rope_delta`, which the vision frontend
fills (`families/qwen3_vl.py`, `positions`, the reference's
`get_rope_index` for images). The layout selector is an array on the
attention module under a `_`-prefixed name: mlx keeps such attributes
out of `parameters()`, so a strict `load_weights` does not miss it as a
weight the checkpoint never had. Tests: `tests/test_mrope.py` (the dense
and the MoE text model; against transformers'
`Qwen3VLTextRotaryEmbedding` when torch is installed),
`packages/mlx-beam-vision/tests/test_qwen3_vl.py`.

`granite4_vision` - `models/granite4_vision.py`, ours (no upstream file):
the text-only view of a Granite Vision 4.1 checkpoint - `language_model`
is the whole text model, `granite` or `granitemoehybrid` by the text
config (the layout upstream's wrappers had until mlx-lm #2082; the file
keeps it, `mlx_beam/engine/layout.py` reads both), `sanitize` drops the
tower and the projectors (the vision package loads them itself) and moves
the nested `model.language_model` up, `make_cache` is the hybrid's.
Without it the loader has no class for
`model_type: granite4_vision` and the CLI cannot load the checkpoint at
all. Tests: `tests/test_vision_core.py`.

The vision towers (`packages/mlx-beam-vision/mlx_beam_vision/_vendor/`,
`tools/vendor.toml` part `mlx-vlm-vision`) are vendored from mlx-vlm too;
that package's own `VENDORED.md` lists them.

`generation batch` - `generate.py`, `BatchGenerator`, `PromptProcessingBatch`:
two constructor arguments. `generation_batch` is the class built at the move
to decoding (`PromptProcessingBatch.generate`) and for the empty batch;
upstream names `GenerationBatch` there, the engine hands in
`mlx_beam.engine.speculative.SpeculativeGenerationBatch`, which decodes
several tokens per call when a proposer drafts them and plainly otherwise.
`prompt_batch` (on `BatchGenerator` only) is the class that prefills, built
for the empty batch and in `_make_batch`; upstream names
`PromptProcessingBatch`, the engine hands in
`mlx_beam.engine.priming.PrimingPromptBatch` when a proposer is configured,
which runs the trunk without the `lm_head` over the prompt chunks and feeds
the hidden states to the draft head. Nothing about the plain path changed:
with the arguments left out the defaults are upstream's classes. Tests:
`tests/test_speculative.py`.

`exact verify` - `layers/attention.py`, `scaled_dot_product_attention`: with
`AS_SINGLE_TOKENS` set (`mlx_beam/mlx_kernels/fused.py`, by
`mlx_beam.engine.exact.exact_forward`) a block of
L queries is attended one query at a time over the keys that its decode step
has, and without a mask where that step has none: how many keys there are
decides which kernel of MLX adds them up (from 1,024 on another one), and
quantized KV sums with the width too; off, the function is upstream's. The switch is a context variable, so it holds for the thread of
the forward alone, and every model imports the function from this file. Tests:
`test_the_exact_switch_sits_on_the_module_every_model_s_attention_is_from`,
`tests/test_exact_verify.py`
(`test_each_query_of_an_exact_block_is_attended_over_the_keys_of_its_step`,
`test_an_exact_verify_crosses_a_number_of_keys_as_single_steps_do`).
Attention a model computes without that function is outside the switch, for
example the sparse path of the DSA models
(`sparse_attention` in `layers/attention.py`; any call of one row and more
than one token takes it past the threshold, a prefill chunk and a verify
block alike), `models/deepseek_v41/layers.py`, the selection of blocks in
`models/minimax_m3_vl/layers.py`, the capped scores of Gear and Gemma 2, the
attention of Phi-3-small, and Muse Spark's vision tower.
A model whose configuration turns on a sparse flag (`sparse_prefill`,
`sparse_attention`) is refused under `--exact-verify on` at start
(`mlx_beam.engine.exact.kernels_gap`): the server reads the flags from
`config.json` before the download, the engine from the loaded model.
Qwen4 MoE is not: `models/qwen4_exp/layers.py`, `Attention.__call__`, reads
the switch itself. Under it each query of a block goes through `_attend`
alone (`_queries_as_steps`), with the keys up to its own, as a decode step
has them: how many keys there are decides which kernel of MLX adds them up
and from where on the indexer picks, and the picked keys of one query and of
several go through different kernels (mlx-lm #2112). For that
`QSAIndexer.__call__` is two methods, `read` (the projection and the cache)
and `pick` (the selection); without the switch the operations are
upstream's. `models/qwen4_exp/config.py` says `sparse_by_token` in
`TextArgs`: the switch reaches the sparse path. Tests:
`tests/test_qwen4_moe.py`
(`test_an_exact_verify_gives_the_bytes_of_single_steps`,
`test_an_exact_verify_reads_as_many_keys_as_each_step_did`).
`models/muse_spark/layers.py`: the product of the router stands in
`MoEGate.__call__`, upstream's in `MoE.__call__`, because the exact forward
reaches a product by the call of the module that has the weights. Test:
`tests/test_exact_verify.py`
(`test_every_product_of_an_exact_block_is_the_one_of_a_step`). A model with
latent attention (`kv_lora_rank`) is refused: a block and a single token read the
latent that its heads share in different ways. `models/deepseek_v2/config.py`,
`models/minicpm3/config.py` and `models/youtu_llm/config.py` say
`caches_latent = False` in `ModelArgs`: these expand the latent for each head
before the cache, and their attention goes through the switch. Tests:
`test_kernels_stop_the_start_where_a_block_can_leave_the_switch`,
`test_the_config_and_the_loaded_model_meet_the_same_coverage`,
`test_kernels_refuse_a_latent_that_the_heads_share`.

`recurrent stash` - `models/qwen3_5/layers.py`, `GatedDeltaNet.__call__`;
`models/qwen3_next/layers.py`, `Qwen3NextGatedDeltaNet.__call__`: when the layer's cache carries a `stash` attribute
that is not None, the layer stores what a partial rollback needs - the conv
input, the state before the call, the projected and normalised `q`, `k`,
`v`, `a`, `b`, the mask and the kernel flag. The speculative verify arms
the stash before its forward over the drafts and, when the target rejects
some of them, redoes the recurrence over the accepted prefix from the stash
(`speculative.rollback_recurrent`) instead of the whole model; attention
caches trim. The kernel advances one token at a time, so the replayed
state is exactly the verify's own state after the accepted prefix (bit for
bit, measured 2026-09-24); a separate forward of just those tokens may
differ by the rounding of its projections at another width - the contract
in `speculative.py`. Without the attribute the layer runs as upstream.
Tests: `tests/test_speculative.py` (`test_committed_tokens_equal_plain_greedy`
with nothing, everything and a ragged mix accepted;
`test_rollback_on_metal_matches_a_shorter_forward` on the Metal kernels).
The stash names its `kind` (`gated_delta`); `models/granitemoehybrid/layers.py`,
`GraniteMoeHybridMamba2Mixer`, keeps the same kind of stash for Mamba-2
(`kind` `mamba2`: the padded conv input, the SSM inputs, the cache's
`lengths` and the state before the call), and `_conv` keeps the padded input
on the module for it. `speculative.rollback_recurrent` replays either kind;
it refuses a Mamba-2 stash whose `lengths` is set, because a kept prefix has
no value for it (a verify runs without `lengths`). Tests:
`test_mamba2_rollback_matches_a_shorter_forward` (within 1e-5; bit for bit
only where the layer's four-token call equals four single steps, and at one
kept token in float32 it differs by 1.8e-7, measured 2026-12-05, M4 Pro),
`test_the_stash_holds_every_argument_the_forward_gave_the_recurrence` (all
three layers), `test_mamba2_rollback_refuses_a_forward_that_ran_with_lengths`
and the Granite class in `tests/test_model_classes.py`. In a batch the rows
keep different counts: the gated-delta replay is one call over the stashed
block with the positions past each row's count masked out (bit for bit the
state of a call per group of equal counts), the Mamba-2 replay one call per
group of rows with the same count, as for a row alone; a row that keeps the
whole block keeps the forward's state. Tests:
`test_recurrent_rollback_rows_with_different_keeps`,
`test_mamba2_rollback_rows_with_different_keeps`,
`test_rollback_on_metal_rows_with_different_keeps`.
`models/qwen4_exp/layers.py`, `GatedDeltaNet.__call__`, keeps the same
stash; it adds its fields to the stash's dict instead of replacing it,
because in the layer with the n-gram embedding two more slots share the
cache and stash first: `NGramEmbedding.__call__` (slot 3, the last tokens,
XOR the stop id as the slot holds them) and `PLELayer._short_conv` (slot 2,
the short conv's window) put the input their slot keeps the last rows of
under `windows`, by slot. The rollback sets each such slot to a slice of
that input, per row where rows keep different counts
(`speculative._rollback_windows`). The block verify of this family runs
on it under each value of `--exact-verify`. Tests: `tests/test_qwen4_mtp.py`
(`test_the_gated_delta_rollback_on_metal_matches_a_shorter_forward`,
`test_the_n_gram_layer_rolls_back_all_four_slots_on_metal`,
`test_rows_of_the_n_gram_layer_roll_back_to_their_own_counts_on_metal`, and
the block verify in `test_committed_tokens_equal_plain_greedy_at_one_row`,
`..._at_two_rows`, `test_the_lookup_s_copies_are_taken_back_under_the_block_verify`
and `test_the_chain_s_rows_keep_the_head_s_history_to_their_committed_tokens`),
`tests/test_speculative.py`
(`test_the_stash_holds_every_argument_the_forward_gave_the_recurrence`).

`routing without a number` - `kernels/expert_routing.py` (Flint, Muse Spark): where a
row of router logits has NaN and fewer numbers than experts to pick, a pick without a
number names the last expert, and the weights of the row are NaN, as with plain
operations. Upstream picks an expert a second time, and for a row of NaN alone one
behind the last, which reads foreign memory. Where `score_eps` is no 0 (Muse Spark)
its weight is 0 then, so the fault is seen nowhere. Test:
`test_a_row_with_fewer_numbers_than_picks_names_experts_there_are`.

`lane remainder` - `layers/recurrent.py`, `ssm_update`;
`models/rwkv7/layers.py`, `Rwkv7TimeMixing._wkv7`: the Metal kernel runs only
for a state size (`head_dim` on RWKV-7) that 32 divides, every other size
takes the plain operations, as `gated_delta_update` already does. The kernels
give each of 32 lanes `size // 32` entries and leave the rest unwritten, so the
output misses their part; below 32 the RWKV-7 kernel does not build. The kernel
of `ssm_update` runs for a call of one token on a state: for each token a model
writes and for the last token of a prompt. The rest of a prompt takes the scan,
which carries every entry and read uninitialized memory where the kernel had
left it. A conversation from the prompt cache was thus answered differently from
the same prompt read from its start (Falcon-H1, Granite 4, Mamba-2, Nemotron-H
and PLaMo-2). Tests: `tests/test_recurrent_kernels.py`.

`rotating merge` - `models/cache.py`, `BatchRotatingKVCache.merge`: a cache
trimmed back to length 0 keeps its buffer, and the source slice `[..., -0:, :]`
is the whole buffer, so the assignment into a zero-width destination raised a
broadcast error and took the generation thread down. Reached by any
sliding-window model reusing a cached prefix across turns. Guarded with
`or l == 0`. Test: `test_rotating_merge_survives_a_zero_length_cache` (a
window that wrapped, then trimmed to 0).

`empty layer` - `models/cache.py`, `UnusedCache`, ours: the place of a layer that
keeps nothing. It takes part in a batch, holds no bytes and tells the KV policy
that there is nothing to quantize. `models/nemotron_nas/model.py`: a block without
attention gets it (`Model.make_cache`); upstream gives one with a linear layer a
`KVCache` that stays empty, and one with neither no cache. The mask comes from the
first cache that attention fills (`NemotronNASModel`). `models/nemotron_h/model.py`:
an MLP or MoE block gets it; upstream has caches for the other blocks alone. So
cache i belongs to layer i, as the layers of a KV profile are counted.
`load_prompt_cache` gives a layer at the end that has no array in the file its empty
cache. Also `extract` of `BatchKVCache`,
`BatchRotatingKVCache` and `ArraysCache` and `finalize` of the first two: a batch
that nothing was written to gives back a row as empty as a new cache, and has no
padding to move. Upstream slices the missing arrays. `CacheList.empty` asks every
part, upstream the first alone. Tests:
`test_a_batch_no_layer_wrote_to_gives_back_empty_rows`,
`test_only_what_the_block_wrote_is_taken_back`,
`test_a_layer_that_fills_no_cache_leaves_every_row_its_own`,
`test_a_cancelled_row_goes_on_from_the_prompt_cache`,
`test_a_layer_that_fills_no_cache_comes_back_from_disk`,
`test_kv_bits_go_only_to_layers_that_keep_something`,
`test_each_layer_has_its_own_place_in_the_cache`,
`test_a_cache_file_keeps_the_place_of_an_empty_last_layer`,
`test_a_kv_profile_names_layers_also_behind_one_without_a_cache`.

`own state` - `models/cache.py`, `ArraysCache.extract`: a row that leaves a batch
gets a copy of its recurrent state, as the other caches give one of its keys and
values. Upstream hands out a slice, which holds the arrays of all rows for as long
as somebody keeps it, the prompt cache for one. Test:
`test_a_row_out_of_a_batch_holds_its_own_recurrent_state_only`.

`rotating window` - `models/cache.py`, `BatchRotatingKVCache.keep_window`, called
by `generate.py`, `_keep_windows`, after each prefill call: a call of several tokens
leaves up to its own length beyond the window, which only the next one would let
go of. The cache now keeps the window alone, in buffers of its own. The next call
reads the same as before; a restore point and the prompt cache hold no more, and the
valve measures what a call takes and not what it gives back meanwhile. Tests:
`test_a_wide_call_leaves_no_more_than_the_window_in_the_cache`,
`test_a_window_without_what_is_beyond_it_goes_on_as_before` (`tests/test_valve.py`).

`batch of new caches` - `models/cache.py`, `ArraysCache` (`merge`, `filter`,
`extend`, `batch_size`): a batch of empty caches keeps the number of its rows and no
padding. Upstream gives each row a left
padding of 0, so every call of a new request carries a mask that hides nothing, and
the recurrent layers take the kernels for masks in place of the packed one. Tests:
`test_a_batch_of_new_arrays_caches_masks_nothing`,
`test_a_row_with_padding_brings_the_mask_back`,
`test_a_padded_call_after_one_without_a_mask_leaves_each_row_its_own`,
`test_rows_that_join_and_leave_give_the_tokens_they_give_alone`.

`rotating mask` - `models/cache.py`, `BatchRotatingKVCache.make_mask` and
`_update_concat`: a call of several tokens puts a rotated ring in
temporal order and keeps at most `max_size - 1` of its entries, trimming
`left_padding` by what it drops. The mask took that trim from `_idx`,
which after a one-token call on a full window (the ring has wrapped) is
the ring's write position, so it trimmed one entry less than the cache:
a row with left padding (from `extend` on either side, from `merge`, or
from a right-padded prefill) lost its oldest key in the window for that
call, and the later layers' keys of that call with it. Both now take the
trim from `_concat_trim_size`.
Tests:
`test_rotating_mask_trims_what_the_update_trims`,
`test_a_joined_row_matches_its_solo_run_after_a_one_token_call`.

`labelled channel` - `tokenizer_utils.py`, `_infer_thinking`, with the
markers in `mlx_beam/families/gemma4.py`: upstream takes `<|channel>thought` as
the opener of Gemma 4's think block, two tokens with the label fixed.
After a tool response the template leaves the turn open and the model
opens the channel itself, writing the label as ` thought` (a different
token): upstream's opener never matches and `<|channel> thought\n
<channel|>` lands in the text. The opener is now `<|channel>` alone, and
`label_end` (`"\n"`) says that a label follows it up to the line
end; the engine's text automaton reads the label at runtime and strips it
whatever token it comes as, which is also what the template's own
`strip_thinking` does. The budget then counts the marker token like any
single-token opener. Tests: `test_a_channel_is_thinking_whatever_token_
its_label_comes_as`, `test_the_channel_family_is_inferred_on_the_marker_
alone`.

`anchored headers` - `tool_parsers/mistral.py`, `_parse_header_calls`:
upstream searches the text for the next `name[ARGS]` header, so a cut-off
JSON list (`[{"name": …, "arguments": {"content": "see other[ARGS]{}"}}, {`)
that fails `json.loads` falls through to the header parser, which reads
`other[ARGS]{}` out of the string argument and returns it as a call. A
header now has to stand at the start of the text or right after the
previous call's JSON, with only whitespace and the model's repeated
`[TOOL_CALLS]` marker in between; anything else is an error, and the engine
returns the block as text. Test:
`test_mistral_headers_are_anchored_never_read_out_of_a_json_string`.

`thinking switch` - `tokenizer_utils.py`, `_infer_thinking_switch`,
`_template_opens_thinking`, `_prompt_opens_thinking`,
`TokenizerWrapper.has_thinking`, `thinking_switch`, `thinking_kwarg`,
`apply_chat_template`: upstream reports
`has_thinking` whenever it finds a marker pair, in the vocabulary or as
`<think>` in the template text, and a reserved pair is no capability
(Granite 4.0 carries `<think>` tokens, its template never writes them, the
model never thinks). The wrapper now reads the template: `thinking_switch` is
`"template"` when it takes the kwarg (`enable_thinking` or `thinking`,
as text or as a renderer's parameter), `None` otherwise; of several named
templates the default one is read;
`has_thinking` holds when there is a switch, the family carries the
reasoning in its frame (Harmony, Muse), or the template opens the marker
itself (distilled reasoning models). Kept from its block, a model without
a switch reasons in the answer, so the API refuses `enable_thinking: false`
for it (`mlx_beam/api/chat.py`, `no_switch`). Upstream sets the kwarg to
`has_thinking` in every render that does not name it, which overrides a template
whose own default is off (Gemma 4). The wrapper sets nothing: the template
decides, and the API sets the switch where a request or the server's arguments
ask for it. `thinking_kwarg` names the variable the template reads, for a
frontend that renders past the wrapper. For two of upstream's inferences
(mlx-lm #1974) the marker's name in the template is no evidence that the
template opens it: `<think>` read from the template text when the
vocabulary has no such token, which that same text selected, and the pair
`[THINK]` / `[/THINK]`, which a template writes around the thinking of a
past message. For these `_prompt_opens_thinking` renders one user message
with the generation prompt and asks whether the text after that message
ends inside the block. A template that only names the marker gives no
thinking: the block stays answer text and a request with thinking off is
answered, not refused. A template that cannot render a lone user message
counts as one that opens nothing. Neither local function reads a template
given as a dict of named templates (upstream's `_chat_template_text`
reads its `default` entry): for such a checkpoint the template is no
evidence of a switch or of an opened block. Tests: `tests/test_api.py`
(`test_the_channel_family_is_inferred_on_the_marker_alone`,
`test_the_bracket_pair_is_a_think_family_behind_the_same_gate`,
`test_a_template_that_tests_thinking_takes_the_switch_under_that_name`,
`test_think_markers_a_template_writes_as_text_open_a_block`,
`test_a_template_that_only_names_a_marker_opens_no_block`),
`tests/test_renderer.py`
(`test_a_think_pair_in_the_vocabulary_is_no_capability_on_ids_alone`),
`tests/test_families.py` (`test_a_family_without_a_switch_refuses_thinking_off`),
`tests/test_harmony_without_reasoning.py`, `tests/test_thinking_default.py`.

`parameter end` - `split_values` and `tagged_values` in
`mlx_beam/tool_schema.py`, for the parsers of `tool_parsers/` whose format
writes a parameter between tags (`atem.py`, `glm47.py` and `laguna.py` through
it, `longcat.py`, `minicpm5.py`, `minimax_m2.py`, `muse_spark.py`,
`qwen3_coder.py`): upstream cuts every parameter at the first end tag, so a
value that contains the tag literally - a file with this markup, HTML - comes
back shortened, with no error. A parameter now ends at the last end tag before
the next parameter or the end of the call, and a parameter without an end tag
is an error (the call was cut short) instead of a silently missing argument. An
opening tag inside a value that has not ended is text where the tool has no
parameter of its name (not for Qwen3-Coder). Any other cannot be told from a
second parameter, so a name seen twice, one a schema with
`additionalProperties: false` rules out, or text left outside of all parameters
(a literal tag split the value) raises instead of overwriting or dropping part
of an argument; the engine then returns the call as text. MiniCPM5 writes a
text with markup in a CDATA block: where a value begins with one, `minicpm5.py`
takes the tags in it for text. Unescaped markup stays ambiguous, so the promise
is "never silently", not "always parsed". Stays after the pin bump unless
upstream fixes it. Tests:
`test_qwen_literal_end_tag_in_a_value`,
`test_qwen_parameter_tag_inside_a_value_is_refused_not_silently_split`,
`test_qwen_text_between_parameters_is_an_error_not_dropped`,
`test_a_value_that_holds_the_end_marker_is_whole`,
`test_a_tag_of_no_parameter_in_a_value_is_text`,
`test_minicpm_takes_the_tags_in_cdata_for_text`,
`test_no_argument_is_lost_without_a_word`.

`typed parameter` - `typed_arguments` with `read_json_first`, `read_text_first`
and `read_text_strictly` in `mlx_beam/tool_schema.py`, for the same parsers and
the `key=value` call of `glm47.py`: upstream has a reader of its own in each
parser. They cut the white space at both ends of a text (a file loses its last
line break), look at the `type` of a schema alone, so a text for an optional
parameter (`anyOf` with null) becomes the number or the object it looks like,
fail on a schema that is `true`, read an integer through `float()` (every digit
past 2**53 is lost), any boolean but `true` as false, and `null` as None before
they look at the schema. The schema now decides, whether it names its types in
`type`, in `anyOf` / `oneOf`, in `allOf`, by an `enum` or a `const`, or in the
schema that a local `$ref` names. A parameter that may be any string keeps its
text, white space included; `null` is None there where the schema admits null,
and a text that is a JSON list or object in full is one where the schema names
that type beside the string. Where the schema names each of its strings
(`enum`, `const`), a text that is none of them has the type that is left: `5`
for `int | "auto"` is the number. A branch no value fits (`{"not": {}}`) does
not count. Any other named type takes the value of that type, whole numbers
with every digit, also as upstream reads it beside JSON: `True` in any case, a
raw line break in a JSON string, one value for a list, Python's spelling and a
value in quotes. The parser of Qwen3-Coder is stricter: it reads JSON alone for
one plain type. MiniMax and MiniCPM5 take `yes`, `on` and `1` and their
opposites for a boolean where nothing else fits. A text of none of the types
goes to the API as it is, whose check mends it or makes the call text again.
Where a schema leaves the type open - it names none, a branch names none, or
JSON does not know the name - each format keeps the rule of its reference: any
JSON value (GLM, LongCat, Muse), or the text and, unless the schema is `{}`,
only a list or an object as JSON (Qwen3-Coder, mlx-lm #1910; MiniMax and
MiniCPM5). The templates of Qwen3-Coder and MiniCPM5 write a null through
Python, so their parsers take `None` too. Tests:
`test_qwen_types_a_value_by_its_schema_and_loses_nothing`,
`test_qwen_a_value_no_branch_of_a_union_takes_is_no_call`,
`test_qwen_text_stays_a_string_where_the_schema_admits_one`,
`test_qwen_parameter_without_any_type_is_read_as_json`,
`test_a_text_reaches_the_client_as_the_model_wrote_it`,
`test_the_type_of_a_value_comes_from_the_schema`,
`test_a_list_or_an_object_beside_a_text_is_read`,
`test_a_value_beside_fixed_texts_has_the_type_it_fits`,
`test_a_fixed_text_has_no_white_space_or_quotes_around_it`,
`test_a_branch_that_no_value_fits_leaves_the_type_to_the_others`,
`test_a_text_that_is_never_a_list_is_not_read_as_one`,
`test_a_number_in_quotes_or_in_hexadecimal_is_one`,
`test_a_boolean_in_other_words_is_one_where_nothing_else_fits`,
`test_a_local_reference_is_read_as_the_schema_it_names`,
`test_a_type_is_an_integer_by_its_whole_name`,
`test_a_reference_can_lead_through_a_list`,
`test_a_reference_that_leads_nowhere_says_nothing`,
`test_a_reference_to_a_schema_that_says_nothing_leaves_the_type_open`,
`test_every_type_of_a_union_behind_a_reference_counts`,
`test_all_of_names_the_type_its_branches_name`,
`test_a_schema_that_says_nothing_about_a_parameter_is_no_error`.

`names as written` - the parsers of `tool_parsers/`: upstream takes the
letters, digits and a few marks for the name of a tool or a parameter, so a
call with `-n`, a dot or a blank in a name is text, or reaches the client under
a part of the name. A name now ends where the format ends it: at its marker
(`gemma4.py`, `function_gemma.py`, `mistral.py`, `pythonic.py`,
`qwen3_coder.py`), or behind the longest name the request declares where a
blank can follow it (`harmony.py`, `glm47.py` for a call without arguments).
The name of a parameter with a blank counts only where the tool declares it,
for Gemma, pythonic calls and Qwen3-Coder: it can be a part of a text without
quotes, or the start of a value behind a tag whose bracket the model dropped.
Qwen4's reference takes any name in front of a line break. In the bare keys of
Gemma 4 a character of the syntax counts likewise; a nested key can have a
blank. `atem.py` undoes what the template escapes in an attribute. Tests:
`test_a_parameter_has_the_name_the_model_wrote`,
`test_a_tool_has_the_name_the_model_wrote`,
`test_gemma_does_not_take_a_part_of_a_text_for_a_name`,
`test_gemma_calls_no_tool_by_a_part_of_its_name`,
`test_pythonic_does_not_take_a_part_of_a_text_for_a_name`,
`test_qwen_a_value_behind_a_dropped_bracket_is_no_part_of_the_name`,
`test_harmony_calls_the_longest_name_the_request_declares`,
`test_muse_reads_a_name_out_of_its_attribute`.

`calls by their tags` - `tokenizer_utils.py`, `_infer_tool_parser` and `load`;
`tool_parsers/qwen3_coder.py`, `parser_for`: upstream knows the format of
Qwen3-Coder by `<tool_call>` and `<function=` with a line break between them. A
template without one (MiMo V2.6) got the parser of JSON calls, which reads none
of its calls. The three tags of the format decide now; of several named
templates, those in the one that renders a request with tools. Such a template
also writes a value right between its tags, so a line break there is the
value's: `parser_for` renders a past call once at the load to see which of the
two it is; the start log and `/health.tools` say which. Tests:
`test_the_tags_choose_the_parser_and_the_template_says_what_is_the_value_s`,
`test_a_named_template_chooses_the_parser_of_a_request_with_tools`,
`test_a_start_says_how_the_template_writes_the_values_of_a_tool_call`.

`calls outside the format` - `tool_parsers/glm47.py`, `tool_parsers/longcat.py`:
a JSON list in a GLM call gives every call of it, where upstream takes the
first. Text that is no call is an error; upstream makes an argument `raw` of
it. A LongCat call without arguments is one, not an `AttributeError`. Tests:
`test_glm_reads_every_call_of_a_json_list`, `test_glm_invents_no_argument`,
`test_longcat_reads_a_call_without_arguments`.
A single word between the markers is a call only to a tool that the request
declares: the API sends a call to another tool on to the client, and in a text
about the markers such a word is none. Test:
`tests/test_tool_parsers.py` (`test_a_word_between_the_markers_calls_no_unknown_tool`).

`whole calls` - `tool_parsers/kimi_k3.py`, `_parse_single_call`: text in a call
outside its arguments is an error, as in the formats with tags. Upstream reads the
arguments that are whole and drops the rest without a word. Test:
`tests/test_tool_parsers.py` (`test_kimi_k3_drops_no_argument_without_its_end`).

`quoted strings` - `tool_parsers/gemma4.py`, `tool_parsers/function_gemma.py`:
both formats are one, with other quotes around a string (`STRING_QUOTES` in
`mlx_beam/tool_schema.py`), and are read by one parser. Upstream's for
FunctionGemma ends a call at the first brace, also in a string, and cuts a list
at its comma. A text without quotes is read for FunctionGemma alone, as upstream
does: a comma ends it, and what follows is an argument only where the tool has
the name. The calls of a block follow each other, so none is taken out of a
string. What Python writes otherwise (`None`, a string in its quotes) the API
mends. Tests: `test_function_gemma_reads_braces_and_nested_values`,
`test_function_gemma_reads_a_text_without_quotes`,
`test_gemma_makes_no_parameter_out_of_a_text_without_quotes`,
`test_gemma_4_strings_and_literals_of_python_are_mended`,
`test_gemma_takes_no_call_out_of_a_string`.

`call that is no Python` - `tool_parsers/pythonic.py`, `_readings` and
`_parse_bare_call`: for a text `ast` does not read (a raw line break in a
string, a text without quotes) upstream searches for `key=value`. It reads a
string in quotes once more as Python, so `"12345"` is a number, and skips what
it does not find. A text that is Python is not touched. One with a name Python
does not take gets another for `ast`. In one with a raw line break, or with
another string Python does not read, every string stays as it is written, as with
upstream: a template that writes the line break raw writes a backslash raw too.
Only `\"` and `\'` are undone, where they hide the end of the string. A call with
a text without quotes is read argument by argument, and a rest is an error, as is
a name given twice. Tests:
`test_pythonic_text_that_is_no_python_keeps_its_strings`,
`test_pythonic_text_that_is_no_python_keeps_its_backslashes`,
`test_pythonic_reads_a_text_in_triple_quotes`,
`test_pythonic_reads_what_stands_beside_a_line_break`,
`test_pythonic_reads_a_text_without_quotes`,
`test_pythonic_loses_no_argument_and_no_call`.

`byte pieces` - `tokenizer_utils.py`, `BytePieceStreamingDetokenizer` and
`load`: a streaming detokenizer over the tokenizer's own byte pieces, chosen
when the loaded tokenizer is transformers' `MistralCommonBackend` over a
`Tekkenizer` (`id_to_byte_piece`, special tokens kept as their text so
`[TOOL_CALLS]` reaches the tool parser). Upstream picks the detokenizer from
the decoder in `tokenizer.json` alone; a tekken checkpoint that carries a
`tokenizer.json` with a ByteLevel decoder got the BPE detokenizer, whose byte
alphabet does not describe the backend's text pieces: U+FFFD and control
bytes in the text, `KeyError` at the final flush. The bytes go through an
incremental UTF-8 decoder: a character spread over tokens is held back, a
byte no sequence can start comes out as U+FFFD at once, `finalize` never
raises; an id outside the vocabulary raises, as the SPM detokenizer does.
Tests:
`tests/test_renderer.py` (`test_the_loader_picks_the_byte_detokenizer_for_tekken`,
`test_tekken_text_round_trips`, `test_finalize_never_raises`,
`test_a_cut_sequence_is_held_and_an_invalid_byte_is_not`,
`test_tool_calls_marker_reaches_the_parser`).

`held text` - `tokenizer_utils.py`, `held` on `StreamingDetokenizer` and on
each detokenizer, `continued`, `_split_held`, `_continues`, `_decode_line` of
the naive detokenizer, `_encode_pieces` (out of `_decode_bytes`),
`_maybe_trim_space` of the SPM detokenizer (out of `_try_flush`): the text a detokenizer holds back for the next token (a lone
space, the bytes of a character) and whether an unfinished character follows
it; `continued` says whether the last token went on with that character, and
`dropped_space` (set in `_add`) that the text began with a space which the
detokenizer dropped: a stop string can begin with it.
`trim_space` is off for a text that goes on from a prompt's: it drops none there. The API
reads them to tell which token wrote which part of the text, for
`logprobs.content`. Upstream keeps it in private fields that differ by class.
The naive detokenizer decodes its line once per token for both reads.
Tests: `tests/test_api.py`
(`test_text_the_detokenizer_held_is_its_own_token_s_at_a_text_stop`,
`test_a_replacement_character_in_several_tokens_is_the_text_of_each`,
`test_each_of_two_unfinished_characters_is_its_own_token_s`,
`test_each_token_of_an_unfinished_character_is_in_its_text`,
`test_the_naive_detokenizer_decodes_the_line_once_per_token`,
`test_a_stop_string_can_begin_with_the_first_space`).

`call ids` - `tool_parsers/mistral.py`, `_tool_call_header_regex` and
`_parse_header_calls`: the header may carry `[CALL_ID]<id>` between the name
and `[ARGS]`, as mistral-common renders a call for the tokenizer versions
that carry ids; the id is taken over as written, an empty one is none.
Upstream's header regex knows no `[CALL_ID]`, so such a call failed to parse
as a whole and came back as text. Test: `test_the_mistral_parser_reads_a_call_id`.

`Qwen4 MoE ahead of upstream` - `utils.py`, `MODEL_REMAPPING`;
`models/qwen4_exp/checkpoint.py`, `sanitize`, `_dequant_fp8` and
`_EXPERT_RE`; `models/qwen4_exp/config.py`, `TextArgs.__post_init__`: the
whole diff of mlx-lm #2140 to these three files, at its head `7b35ab5`
(open on 2026-12-06; the pin has the model package, not the family). The
`model_type` `qwen4_moe` loads as the package `qwen4_exp`; `sanitize`
multiplies the n-gram table's own scale tensor
(`ngram_embedding.weight_scale`) into the table and drops the key, stacks
experts stored one by one, dequantizes FP8 weights with 128 x 128 block
scales and FP8 table rows, and drops a tower under `model.vision_tower.`;
a config that names its QSA layers `indexed_attention` reads as
`full_attention`. Without it a converted Qwen4 MoE checkpoint is refused
by name, and with the name alone the strict load stops at the scale key.
The files equal the pull request's, so the entry goes when the pin passes
its merge. Tests: `tests/test_qwen4_moe.py` (upstream's layout test with
the table scale, one test for each other part of the diff, and
`test_a_checkpoint_packed_per_module_loads_by_its_tensors`).

`backend loader` - `tokenizer_utils.py`, `load`: a key `backend_loader` in the
tokenizer arguments names a callable `(model_path, **arguments)` that returns
the tokenizer in place of `AutoTokenizer.from_pretrained`; the detokenizer and
the wrapper are chosen for it as for any other. Upstream has no way to hand in a
class of the caller. `mlx_beam.renderer.choose` names
`mlx_beam/chat_formats/mistral_system.py` there, whose backend writes the default
system prompt that mistral-common leaves out. Without the key nothing changes.
Tests: `tests/test_mistral_system_prompt.py`.

`native loader` - `tokenizer_utils.py`, `load`: a key `native_loader` in the
tokenizer arguments names a callable `(model_path, eos_token_ids=...)` that
returns the finished `TokenizerWrapper`. The key is taken out before
anything else is read; with it, `AutoTokenizer.from_pretrained` is not
called and no argument is passed on, `trust_remote_code` included. Upstream
loads every tokenizer through `AutoTokenizer`; a Qwen4 MoE checkpoint
ships its tokenizer and prompt format as Python (`auto_map`), which this
tree never runs - `mlx_beam/tokenization/qwen4.py` reads the vocabulary
files and encodes itself, and `mlx_beam.renderer.choose` hands its loader in under the key.
Without the key nothing changes. Tests: `tests/test_qwen4_serving.py`
(`test_no_code_of_the_checkpoint_runs_at_load`,
`test_a_start_with_remote_code_allowed_runs_none_of_it`).

`client text` - `tokenizer_utils.py`, `TokenizerWrapper.apply_chat_template`
(`client_text`, `_written`, `_template_for`): the prompt is rendered as text and
encoded by `mlx_beam.client_text`. There a control token whose name comes from a
text of the request is ordinary text, as far as that module says, and every
other prompt has the ids that the tokenizer gives. Upstream lets the tokenizer
render and encode in one step. Tests: `tests/test_client_text.py`.

`return_dict` - `tokenizer_utils.py`, `TokenizerWrapper.apply_chat_template`: a
true `return_dict` is a `ValueError`. Upstream sets it to false, so a caller
that asked for a dict got ids. Test: `tests/test_request_fields.py`
(`test_the_wrapper_refuses_an_output_it_does_not_give`).

`renderer settings` - `chat_templates/deepseek_v32.py`,
`apply_chat_template`: an argument of `encode_messages` that is no variable of
the template is a `ValueError`. Upstream passes every one on, so a request's
`chat_template_kwargs` could leave out the begin marker
(`add_default_bos_token`) or put turns in front of the conversation
(`context`). A renderer names its variables in `VARIABLES` and the rest in
`SETTINGS`, which the start and the API refuse too. Test:
`tests/test_request_fields.py`
(`test_a_renderer_in_python_takes_its_variables_alone`).

`qwen4 positions` - `models/qwen4_exp/layers.py` (`Positions`, `QSAIndexer`,
`Attention`, `DecoderLayer`) and `models/qwen4_exp/model.py`
(`Qwen4ExpModel`, `Model`): the trunk takes `position_ids` and `rope_offset`
beside `input_embeddings`, as the text models of the other Qwen vision
families do (`multimodal positions` above), and rotates by them in three
places: the attention's queries and keys, the indexer's query, and each
key block of the indexer, at the position of the block's first token. A
block can begin up to `indexer_compress_ratio - 1` tokens ahead of a call,
so `position_ids` may hold the positions of those tokens first;
`positions_before` on the trunk says how many, and the engine's prefill
hands them. A call that starts inside a block without them is refused. With
`rope_offset` every token, the first token of each key block included,
sits at its index (the cache's offset, 0 without a cache) plus the row's
shift, as long as that sum is 0 or more: mlx's fast RoPE kernel rotates a
position below 0 wrongly (mlx 0.32.5). In the engine's decode the sum is
at least the prompt's largest position plus one; the engine refuses a
prompt whose last tokens do not sit at their index plus the shift.
`mrope` on the trunk says whether its rope parameters name the
interleaved MRoPE section that explicit positions need; without it the
engine takes no image positions.
`image_placeholder_ids` on the trunk asks the prefill for the image
placeholder's own id at an image's positions: the n-gram layer hashes the
ids it is given, as the reference implementations do. Upstream's image
input (mlx-lm #2141, open on 2026-12-06) keeps the positions in an extra
cache that cannot trim, which the speculative verify needs; here the
caches stay upstream's. Neither keyword given: upstream's path. Tests:
`tests/test_qwen4_images.py`,
`packages/mlx-beam-vision/tests/test_qwen4_vision.py`.

`hyper-connection streams` - `models/qwen4_exp/model.py`,
`Qwen4ExpModel.__call__`: a keyword `streams` (default False) returns the
hyper-connection streams after the last layer, `hc_count` times the hidden
size wide, instead of the state the final mixer merges from them. The
draft head of a Qwen4 MoE checkpoint reads the streams of the position
before it; upstream's call returns only the merged state, and the engine
would otherwise carry a copy of the layer loop. `mlx_beam.engine.proposer.trunk`
calls the model with the keyword and composes the logits as
`lm_head(mixer(streams))`; the warm-up holds that composition to the
model's own forward (`check_head`). Without the keyword the call is
upstream's. Tests: `tests/test_qwen4_mtp.py`
(`test_the_trunk_hands_out_the_streams_and_its_head_gives_the_model_s_logits`).

`router in float32` - `models/qwen4_exp/layers.py`, `SparseMoeBlock.__call__`:
a comment alone, the code is upstream's. It gives the reason why the router
departs from the reference, which computes the logits in the type of the
model. Test: `tests/test_accuracy.py`
(`test_a_step_loses_no_more_than_the_roundings_of_its_type`).

`routed experts` - `models/qwen4_exp/layers.py`, `SparseMoeBlock`: a call of
few tokens on a GPU takes two kernels of our own
(`mlx_beam/mlx_kernels/routed_experts.py`) for the experts, the shared expert
and their sum, where upstream queues some twenty small operations and the GPU
waits for the CPU. `experts_gap` says why a block cannot: its weights are not
packed, or in a way the kernels do not read. Such a block, a longer call and
the CPU run upstream's steps. Tests: `tests/test_routed_experts.py`,
`tests/test_accuracy.py`.

`residual streams` - `models/qwen4_exp/layers.py` (`GatedResidual`,
`_write`, `DecoderLayer`) and `models/qwen4_exp/model.py`
(`Qwen4ExpModel.__call__`): a call of few tokens on a GPU takes two kernels of
our own (`mlx_beam/mlx_kernels/residual_streams.py`) for a write into the
hyper-connection streams and the read after it, where upstream queues fifteen
small operations. So that a write and the next read share a call,
`DecoderLayer.with_open_write` hands its last write to the next layer;
`DecoderLayer.__call__` closes it and gives what upstream's gives. The write
after the last layer stays apart from the mixer's read, for the draft head.
`streams_gap` says why the connections run upstream's steps, as a longer call
and the CPU do. Tests: `tests/test_residual_streams.py`,
`tests/test_accuracy.py`.

`gated delta net` - `models/qwen4_exp/layers.py`, `GatedDeltaNet`: a call of
few tokens on a GPU takes one kernel of our own
(`mlx_beam/mlx_kernels/gated_delta_net.py`) for all that stands between the
projections of the linear attention, where upstream queues sixteen small
operations, most of which wait for the one before. The cache keeps upstream's
two slots and types, so an entry of the prompt cache fits both. A mask and
per-row lengths go into the kernel; for a speculative verify it leaves
`replay` in the recurrent stash, which runs the recurrence over the kept
tokens again. `net_gap` says why a net runs upstream's steps, as a longer call
and the CPU do. Tests: `tests/test_gated_delta_net.py`,
`tests/test_accuracy.py`.

Fixed upstream and therefore not carried: the float32 promotion in
`BatchKVCache.extend` when a fresh prompt joins a batch (mlx-lm #1491).
Carried until the pin moved to `c4c9c76`, now upstream's code: `apply_top_p`
sums in float32 and keeps the most likely token for a top_p float32 can hold
(mlx-lm #1912, `87b7b58`; the entry `top-p floor` carries what remains);
`ArraysCache.make_mask` combines `left_padding` and `lengths`, so a
right-padded prefill after `merge()` of fresh caches masks by its lengths
(mlx-lm #1227, `8eb6c70`; `test_arrays_cache_masks_a_right_padded_prefill_by_its_lengths` stays);
the two tool-parser fixes picked ahead of the old pin (`e99e3df`, #1881;
`5681834`, #1394) are inside the pin
(`test_qwen_parameter_without_closing_bracket`,
`test_mistral_json_list_and_cut_call` stay).
Carried until the pin moved to `2d4df8d`, now upstream's code: Muse
Glimmer's `sanitize` drops the tower, the adapter and the projection under
either layout (`vision_tower.*` and `model.vision_tower.*`; mlx-lm #2082,
`models/muse_glimmer/checkpoint.py`;
`test_muse_glimmer_loads_with_its_tower_under_either_layout` guards it).

## Adapted code

Our own code that began as somebody else's. No tool compares it with its
source: a later release there is something to read for ideas, not something
these files are taken from again. The file head names source, version and
license, the license text ships with the package, and `[adapted.<source>]` in
`tools/vendor.toml` lists files and license text for the inventory check.

| File | Source | Version | License |
|---|---|---|---|
| `mlx_beam/engine/kv_batch.py` | `mlx-optiq`, `runtime/kv/batch.py` | 0.5.6 | MIT, `licenses/mlx-optiq.txt` |
| `mlx_beam/mlx_kernels/fused_quant_sdpa.py` | `mlx-optiq`, `runtime/fused_quant_sdpa.py` | 0.5.6 | MIT, `licenses/mlx-optiq.txt` |
| `mlx_beam/api/text_state_machine.py` | mlx-lm, `generate.py` | `dcbcf78` | MIT, `mlx_beam/_vendor/mlx_lm/LICENSE` |

`mlx-optiq` is on PyPI (https://mlx-optiq.com) and has no public source
repository. 0.5.7 checked 2026-09-15 and 0.5.8-0.5.10 checked 2026-09-17: both files unchanged, nothing taken. New in 0.5.9, noted for later: a GQA decode/verify attention kernel for head dim 256 (`ops/gqa_decode_attention.py`, MLX's own kernel with the template constants for dim 256, up to 16 query positions, enabled per tested model only) and a chunked verify attention for 5-15 positions (`ops/chunked_verify_attention.py`) - both for unquantized KV, so they do not touch the tiled path taken here; candidates for the speculative verify pass once it exists, to be measured on our hardware first.

The two files from it are ports, not copies: they were written against mlx-lm
0.31.3 and installed themselves by monkeypatching at run time. Here they target
the vendored mlx-lm and are wired in explicitly - its `layers/attention.py`
calls the tiled attention, and the engine builds the quantized per-request
caches itself and hands them to `BatchGenerator.insert`.

### Changes against the source

`mlx_beam/engine/kv_batch.py` - `BatchQuantizedKVCache`,
`MergeableQuantizedKVCache`: imports from the vendored mlx-lm; `state` carries
`_idx`, `group_size` and `bits` (mlx-lm has no `meta_state`);
`keys_and_values()` instead of returning slices from `update_and_fetch`;
`merge` takes bits and group size from any cache that carries them - fresh prompts hold no keys, and taking the
defaults from the first populated cache silently turned a 4-bit configuration
into 8-bit batches (measured: greedy output under 4, 8 and mixed bits
byte-identical); `MergeableQuantizedKVCache.keys_and_values` tolerates an
empty cache, as do `extract` and `finalize` of the batch; `merge` refuses caches quantized differently instead of
writing packed rows of one width into another. Dropped: the per-layer
`mx.eval` in `update_and_fetch` (the generator evaluates every cache's
full state after each prefill call, before it clears the buffer pool - the
corruption that eval guarded against cannot arise there),
`quantize_batch_cache_layer`, `install_batch_kv_quant` (the monkeypatch
installer). Tests: `tests/test_quantized_kv.py`.

`mlx_beam/mlx_kernels/fused_quant_sdpa.py` - the tiled attention as a plain
function with the support check next to it; `install`/`uninstall` and the
module-level original dropped. The chunk width is an argument (`n_chunk`, default 512).
Five changes to the kernel itself: it accepts the bool masks the batch
caches build (per-row left padding; the original only knew "causal", so it
never ran on the batch path), it takes a mask for each query head beside one
for all, it runs from `MIN_TILED_QUERIES` (64) query
tokens on rather than from two - the original switched at one, and a
speculative verify of four tokens paid +40 ms per step at 32k context on
the tiles against the stock path (2026-09-19, M4 Pro, Qwen3.8-27B, 8-bit
KV) - and the running max, sum and output accumulate in float32 across
tiles - fp16 stops resolving the sum past a few thousand tokens. In fp16 a tile
without a visible key gets no weight, because its values added up can be more
than the type holds. Tests: `test_hidden_tiles_add_nothing_in_float16`,
`test_tiled_sdpa_matches_stock`,
`test_tiled_sdpa_matches_stock_with_a_batch_mask`,
`test_prefill_takes_the_tiled_path`.

`mlx_beam/api/text_state_machine.py` - `_build_trie` and `TextStateMachine`
as mlx-lm's `generate.py` had them at `dcbcf78`, with another `step`. mlx-lm
replaced the class with a reader over five fixed states that returns content,
reasoning and tool calls (mlx-lm #1973, `ab7f704`). `mlx_beam/api/text.py`
drives states of its own (`frame`, `label`) and decides at each marker where the
text behind it goes; the reader offers none of that, and beam does not use it.
`step` goes up to the first control sequence and returns the text in front of it
and the sequence; what follows waits for the next step. Upstream's released the
text around a marker as one string with only the end state, so a `<` held back
inside a think block came out with the block's close and was read as the
answer's. `step` also reads the held text once: the class
went on from the node the held text had reached and walked that text a second
time, so a stop word whose start repeats (`\n\n`, `###`, `  x`), or that begins
where another stop word or a marker ends, could leave part of itself in the text
or match text that was not there. A caller can say how much of the text's start is
text whatever it spells (`plain`). `flush` and `discard` are left out. Tests:
`tests/test_api.py`
(`test_a_marker_prefix_held_back_before_the_close_stays_in_the_block`,
`test_text_around_a_marker_in_one_segment_goes_to_both_sides`,
`test_a_stop_word_begun_in_an_earlier_token_matches_as_written`),
`tests/test_stop_strings.py`.

## mlx-vlm

| | |
|---|---|
| Upstream | https://github.com/Neywa-Labs/mlx-vlm (the repository's former address, `Blaizzy/mlx-vlm`, redirects there) |
| Commit | `d3effe6db7dbb16747529738b985709da36b864f` (2026-12-04), the commit tagged `v0.8.3`; both parts of `tools/vendor.toml`, `mlx-vlm` and `mlx-vlm-vision`, pin it |
| License | MIT, `mlx_beam/_vendor/mlx_vlm/LICENSE` (upstream's file, the same text at `v0.7.1` and `v0.8.3`) |
| Taken | `models/quantized_verifier.py`, `models/exact_speculative_verify.py` here; the towers of the vision package are listed in `packages/mlx-beam-vision/mlx_beam_vision/_vendor/VENDORED.md` |
| Left out | everything else: the models, the processors, the server, and the two kernel files beside the verifier (below) |

A commit pin rather than the wheel so the vendor clock can say how far
upstream moved on exactly these files. Two files,
`mlx_beam/_vendor/mlx_vlm/`:

- `quantized_verifier.py` (`models/quantized_verifier.py` upstream): Metal
  kernels for quantized projections that give, for a block of T rows, the
  bytes T single-row calls give (affine 4/5/8 bit, group 32/64/128, plus
  fixed-format and MoE variants), and the native per-position fallback
  `_exact_time_batch`.
- `exact_speculative_verify.py`: the dense GEMV block kernel, kept with its
  neighbour; not called yet.

### Local changes

`switch import` - `quantized_verifier.py` imports `QuantizedSwitchLinear`
from the vendored mlx-lm (`layers/moe.py`) instead of mlx-vlm's own module
(`models/switch_layers.py`, not vendored). The file uses the name for type
checks, so a model's expert layer - which is mlx-lm's class here - is
recognised. The engine does not call the functions that take such a
layer; it projects an expert layer per position itself. Nothing else
changed.

### What changed upstream from v0.7.1 to v0.8.3

`quantized_verifier.py`, three commits:

- mlx-vlm #2528: the kernels add up the input row in float32 (each
  element is promoted before the sum), as MLX's own single-row kernel
  does: the block kernels at 4 and 5 bit (`load_vector_exact`; the 8-bit
  path added in float32 before) and the expert-layer kernel at 2 to 6 bit
  (`load_quantized_vector`, which the engine does not call). The old text
  added in the input's 16-bit type and promoted the sum, which rounds
  differently. Measured on a 512-to-64 layer, blocks of 2 to 12
  rows against single-row calls of the same layer (2026-12-06, M4 Pro,
  mlx 0.32.5, Metal; group 32 and 64, float16 and bfloat16): with the old
  text 195 464 of 414 720 output elements differ, all of them at 4 and 5
  bit and none at 8 bit; with the new text none differs. The kernel
  follows MLX: a second run with other inputs gives the same picture on
  mlx 0.32.4 and 0.32.5 (old text 195 734 of 414 720, new text none) and
  the opposite one on mlx 0.32.3 (old text none, new text 195 734), so
  the floor of mlx is 0.32.4 with this pin, as upstream's is. For the
  engine: a model with 4- or 5-bit layers failed the warm-up check of
  the exact verify from mlx 0.32.4 on and ran the plain block
  verify (`/health.speculative.exact` said so); the kernel is no longer
  the reason. On a 4-bit Qwen3.5 9B with its bundled draft head the
  engine now keeps the kernels, bit-equal at warm-up, where it fell back
  under the old pin (2026-12-06, M4 Pro, mlx 0.32.5). Tests: `tests/test_vendor_mlx_vlm.py`
  (`test_the_block_kernel_gives_the_bytes_of_single_row_calls`,
  `test_an_exact_forward_projects_a_block_through_the_kernel_bit_equal`).
- mlx-vlm #2696: `supports_quantization` takes
  `nn.QuantizedAllToShardedLinear` beside `nn.QuantizedLinear`, and the
  module imports `mlx.nn.layers.distributed.sum_gradients` (present from
  the mlx floor on). The engine hands the kernels only layers whose type
  is exactly `nn.QuantizedLinear`.
- mlx-vlm #2697: `exact_quantized_linear` sends a block to a batch kernel
  in `models/quantized.py`, imported inside the function. That file is
  not vendored, so here `exact_quantized_linear` and the two functions
  that call it, `decode_quantized_linear` and `decode_quantized_argmax`,
  raise `ModuleNotFoundError` for a block of an affine, mxfp4 or mxfp8
  layer, and `exact_quantized_linear` also for nvfp4 (one row still
  works). The engine calls none of them (`optimized_affine_linear` is what
  it takes, and it does not lead
  there). `test_the_engine_reaches_no_function_that_needs_a_file_the_tree_lacks`
  holds both halves: which function imports outside the tree, and that
  the engine's one does not reach it.

`exact_speculative_verify.py`: unchanged.

Not taken, beside the verifier upstream: `models/quantized.py` (the batch
kernel above, for 2 to 8 sequences of 2 to 8 rows each; the engine keeps
to the block kernel and the per-position fallback) and
`models/masked_quantized.py` (masked kernels for expert layers, imported
by upstream's `switch_layers.py` and two of its models, not by the
verifier).

### Where it is used

`mlx_beam/engine/exact.py`: inside `exact_forward()` every
`nn.QuantizedLinear` of the model (its class swapped to a subclass of ours at
start, the instance and its weights untouched) projects through
`optimized_affine_linear`; where that does not serve the block, and for every
other module that multiplies by weights of its own (a `nn.Linear`, a router, a
`SwitchGLU` or `SwitchMLP` as a whole, an embedding that is the output
projection too), each token takes the native call of a step. The vendored
`scaled_dot_product_attention` attends one query at a time under the same
switch (`AS_SINGLE_TOKENS`, the `exact verify` change to mlx-lm's
`layers/attention.py`). Our own fused kernels (`mlx_beam/mlx_kernels/`) then take
a block of any length where they take its tokens one by one.
The engine measures nothing of it at start: `/health.speculative.exact`
names the path and the exact classes on the model, and a model the switch
does not cover is refused (`exact.coverage_gap`). Tests:
`tests/test_exact_verify.py`, `tests/test_speculative.py` (`test_exact_install_…`, `test_width_check_…`,
`test_kernels_…`), the `kernels` mode of `tests/test_model_classes.py`;
most tiny models of those tests do not reach the Metal block kernel
(unquantized, or not 512 wide):
`test_kernels_take_a_block_of_three_rows_through_the_metal_kernel` does,
and `tests/test_vendor_mlx_vlm.py` runs it on a layer of its own. The Metal
kernels themselves run on Apple silicon only; the CPU suite exercises the
fallback path.
