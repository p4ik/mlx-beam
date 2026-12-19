# Changelog

All notable changes to mlx-beam. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
PEP 440 with SemVer meaning (`0.y` may break, `0.y.z` fixes).

## [Unreleased]

## [0.1.0a13] - 2026-12-19

### Added
- The prompt cache can outlive a restart: with `--prompt-cache-dir` the
  engine writes its store on a clean stop (within
  `--prompt-cache-save-seconds`, system entries first, then conversations
  newest first) and reads it back once it is ready. An entry is taken only
  for the same model files, KV layout, format, MLX version, mlx-beam
  version and vendored mlx-lm commit (an image entry also needs the same
  vision packages, vendored tower commit and processor settings); anything
  partial, damaged or from another configuration is a miss and is removed.
  A second process on the same configuration is refused at start. The
  directory holds only what the cache writes: anything else in it but
  Finder's `.DS_Store` file stops the start, and so does a mode or an ACL
  entry that lets others than its owner in (on Linux an entry of its
  default ACL, which what the cache writes would inherit). A new directory,
  made at the start or by a save when it went in operation, gets mode 0700
  and none of the ACL entries it would inherit; it is made under a name of
  its own and takes its name only when it is still private and empty, so
  one that others opened or wrote into is never used; it never takes the
  place of one another process made meanwhile. On a file system without
  ACLs and without a rename that keeps the target (such as FAT and exFAT on
  macOS) it is made under its name with mode 0700; with ACLs and without
  such a rename, the start asks to make it by hand. Its caches are capped
  by `--prompt-cache-disk-bytes` (default 100 GB): at the start and at each
  save, whole caches of other configurations go while they exceed the cap,
  the least recently saved first, never one another process holds. A model
  with a cache class the store does not carry is refused at start, with the
  classes named.
  `/health.prompt_cache.persistent` reports what was loaded, saved,
  skipped and evicted. The key of a token rotated at other positions
  (after an image) is now a fixed hash, the same in every process.
- `/health.vision.vendored` names the upstream commit of the vendored code
  the loaded tower runs (`{"mlx_vlm": "<commit>"}`), and `{}` for a tower
  built only of the vision package's own code (Gemma 4's encoder-free
  models, 12B and up).
- Speculative decoding runs for every row of a batch: one verify forward
  over all rows, acceptance, limits and rollback per row; the regulator
  measures the plain step and the cycle cost per batch width and parks a
  width that loses; the warm-up runs a two-row cycle so the first measured
  cycle of a batch does not pay for the block's first shapes.
  `/health.speculative.by_width` reports cycles, drafted and accepted
  counts and the park state per width, `regulator` its costs, rates, depth and park state per
  width, `exact.rows` the width check of the block verify at one and two
  rows, each on both ways a batch comes to its caches (`packed`,
  `masked`). The positions verify still verifies one row at a time (a
  batch decodes plainly under it); `--exact-verify kernels` cycles a batch
  at every width.
- `/health.speculative.image_rows` says whether a row with an image may
  draft: `{"draft": true, "reason": null}` where image rows draft as
  before, `false` with the reason for Qwen4 MoE. The field is there only
  where an image row can be served: the text model takes `position_ids`
  and its rope parameters name the interleaved MRoPE section it rotates
  them by (the text models of the Qwen vision checkpoints). A Qwen3 text
  model without that section has no such field, as any other model.
- Qwen4 MoE checkpoints (`model_type` `qwen4_moe`, for example
  Qwen4-35B-A3B and its MLX conversions) are served, text and, with
  `mlx-beam[vision]`, images.
  - The family ships its tokenizer and its prompt format as Python inside
    the checkpoint. mlx-beam never runs that code, with
    `--trust-remote-code` neither (the flag is reported as without effect):
    the vocabulary is read from the checkpoint's `tiktoken.model`, else
    from its `tokenizer.json` when that file's merges are the ones the
    rank algorithm forms from its vocabulary and its other settings are
    the family's (its ByteLevel pre-tokenizer names `add_prefix_space` and
    `use_regex` as false; the `tokenizers` library reads a missing
    `use_regex` as true). A vocabulary that does not name the control
    tokens the format writes stops the load. The encoder and the
    chat format are part of the engine, compared with the output of the
    family's reference encoder on its real vocabulary. A conversation is
    encoded part by part, each text part of a message on its own, so the
    text of a message never becomes a control token. `/v1/completions`
    reads the text of a control token in a raw prompt as that token.
    `/health.template` says `source: qwen4` and the file the vocabulary
    came from. `--chat-template` is refused at start, for a repository id
    before its weights are fetched.
  - The model loads through mlx-lm's `qwen4_exp` package with the changes
    of mlx-lm #2140: the family name, the checkpoint layouts of the
    original and of the conversions, the n-gram table's scale, FP8
    weights. A checkpoint packed per module is read by its tensors.
  - Thinking: `reasoning_effort` reaches the format as `low`, `high` or
    `xhigh` (another word as the nearest of them); `off`, `none` or
    `enable_thinking: false` switch the block off. A word in
    `chat_template_kwargs` is read as the same word at the top, a server
    budget of 0 included. A server default from `--chat-template-args`
    yields to the request's own switch or word; a request that switches
    thinking off and names a level, or switches it on and says `off`, is
    a 400 that names both fields, and so is one that sends its switch or
    its word both at the top and in `chat_template_kwargs` with two
    different values. In `--chat-template-args` such a pair, an unknown
    effort word or a switch that is not a boolean stops the start. A
    reasoning budget closes the block with `</think>` alone, as the
    format writes it.
  - `<think>`, `</think>`, `<tool_call>` and `</tool_call>` are boundaries
    only as their control tokens, as the family's reference parser reads
    them: the same characters written as ordinary text stay text, in the
    answer and in the reasoning, so a call shown as an example runs no
    call. The reasoning budget and the answer end a block at the same
    token. A client's stop string is matched on the text as written: it
    may begin, end or lie inside a marker's control token or run across
    one, and no part of it shows. Of a marker it covers in part, the
    part before it stays where the client sees that marker as text (for
    example on the completions endpoint, a call marker in a request
    without tools, the block's markers where the server does not split the
    reasoning out); a marker that is a boundary goes whole. A stop string
    that lies wholly inside a marker's text ends the answer at that
    marker's control token. Where only the text finds a stop string, the
    tokens held for it count as not shown: the completions endpoint lists
    them in its logprobs, as it does when the stop string's own ids end
    the answer. Text held back for a stop string that does not complete
    comes out as it would without one, its logprobs too.
  - Tool calls are read in the `qwen3_coder` markup by the engine's parser
    for this family (`/health.tools.parser` says `qwen4`), also with
    `\r\n` line ends; a value keeps its own line ends and any end tag
    written in it. A value is typed by the engine's own rule: `null` is
    null where the parameter's schema admits null, a nullable string's
    too, as the format writes a missing value; a string parameter keeps
    its text (`null` too where it does not admit null), another type takes
    the text's JSON value when it is of that type, the text otherwise, and
    a parameter whose schema names no type takes the text's JSON value,
    the text when it is none. Values are read as strict JSON: a raw line
    break or other control character in a string, `NaN` or an infinity
    leaves the value as text. An integer keeps every digit. A text that
    fits none of the types the parameter's own `type` names goes to the
    repair ladder: it is converted where the ladder reads it as one of
    them (`True`, `007`, a list with a trailing comma, `None` where null
    is named), and the call goes back as text where it does not (`yes`
    for a boolean, `1` for an array). A call written inside the think
    block is reasoning, for the answer and for the reasoning budget, as
    the family's reference parser reads it. A call that names a parameter
    twice goes back as text (the family's reference parser keeps the last
    value). An answer that ends at either of the two stop ids is complete.
  - Images: the checkpoint's Qwen3-VL tower encodes them. The engine's
    format writes one vision-start, image-pad and vision-end per image
    part, and the pad grows to the image's token count; the pixels come
    from the image processor transformers ships for the checkpoint's
    `preprocessor_config.json` (Qwen2-VL's). The processor code the
    checkpoint ships is never loaded, with `--trust-remote-code` neither.
    Every token rotates at its time, height and width position (MRoPE) in
    the attention, in the sparse indexer's query and in its key blocks,
    each block at the position of its first token; the n-gram embedding
    reads the image placeholder's own id there, as the reference does.
    The format puts tool results into the order of their calls; an image
    in a tool result moves with its result, also when a client sends the
    results in another order. With speculative decoding an image row of
    this family decodes without drafts, whatever the proposer (a verify
    cycle over such a row is not proven), the draft head keeps no history
    for it, and `/health.speculative.image_rows` says so.
    Video and audio parts are a 400, and so is an argument in
    `chat_template_kwargs` that asks for another output than one list of
    ids (`padding`, `truncation`, `return_tensors`, `return_dict`) in a
    `/v1/chat/completions` request with an image; `max_length` alone is not refused and changes
    nothing. `/health.vision` names the tower
    family `qwen3_vl`, `positions: mrope`, the vendored commit and the
    processor (`source: transformers`, its class and backend). A
    checkpoint whose rope parameters name no interleaved MRoPE section
    serves text only: the vision package is refused at load, and
    `/health.vision.refused` says why. A prompt
    built outside the chat API whose image ends fewer than four tokens
    before its end is refused: the decode reads those tokens at their
    index plus the delta.
  - `--draft-model bundled` drafts with the checkpoint's own draft head
    (its `mtp.*` tensors): one decoder layer with hyper-connections that
    reads the trunk's streams before their final mix, each stream normed
    on its own, packed module by module as its tensors are; a tensor of
    the head that no module takes, a module without its tensor, or a
    config that sets `mtp_use_hidden_state_from_layer` to any value but
    `null` (the head reads the hidden state of the last layer and takes no
    setting for it) stops the start. The head
    keeps its history in the window the other heads
    keep, its indexer cache cut in step with its attention cache, and the
    entries of chained drafts that held. `/health.speculative.proposer`
    names the form (`qwen4_mtp`) and the packings found (`packings`,
    `unpacked`).
  - The family speculates with the head, `--lookup` or both
    (`model_type` `qwen4_moe` or `qwen4_exp`) through the block verify,
    under `--exact-verify auto` and `off`; `kernels` refuses it at start,
    because its attention takes a sparse path the exact kernels do not
    reach (see `--exact-verify` under Changed). The block verify takes a
    rejected draft back on every layer: the gated delta layers, the n-gram
    layer's context and short conv from what their forward stashed, both
    caches of each attention layer by trimming.
  - Refused at start: `--kv-bits` (no layer takes a quantized KV cache).
  - `--prompt-cache-dir` keeps this model's entries across a restart,
    both caches of each attention layer and the draft head's history
    included.
  - `--stream-ngram-table` leaves the n-gram table in the checkpoint's
    files (12.8 of the 35.2 GB of the 4-bit conversion): each forward
    reads the rows of its tokens in one pass, from the row shards the
    conversions store or from one table per head, and dequantizes them as
    the table in memory does, with the same bits on Metal and on the CPU.
    The page cache is the only cache. A checkpoint of another family
    (refused before its weights are fetched), a model without such a
    table, a table that is not affine-packed in whole groups per row, a
    table scale other than 1.0, a quantization map that disagrees with the
    tensors, row shards of unequal length, a table in two layouts or one
    part of it under two names, or an array of the table still reachable
    from the model after the swap stops the start. A read error (a short
    read, an I/O error, a failed `fstat`, or a file whose size or
    modification time changed since it was indexed) stops the engine, and
    every running request gets it. `/health.streamed.ngram_table` reports
    the layout, the rows and bytes left on disk, the arrays the streamed
    embedding holds (the hash's constants alone), and the passes, rows,
    reads, bytes and read errors so far.
  - Checked on tiny random-weight models and a small vocabulary in the
    checkpoint's file formats; with images also against transformers' own
    Qwen4 MoE classes on the same weights, where torch and a transformers
    that has the family are installed.
- `--lookup` drafts from the request's own context: when its last
  `--min-lookup-match` tokens (default 3, from 2 to 16) occurred before -
  in the prompt, the part the prompt cache covered included, or in what the
  row wrote since - the tokens that followed them are proposed, a match of
  m tokens 2m of them, up to `--max-lookup-tokens` (default 16, at most 32)
  whatever depth the regulator picks for a draft head. It needs no draft
  head and serves any model the verify path serves and whose recurrent
  layers, if it has them, can take a verify block back. Beside
  `--draft-model bundled` the lookup goes first and the
  head drafts where it finds nothing; the head's history stays whole
  either way. The regulator's acceptance table, prices and park are the
  head's alone: in a cycle beside the lookup's rows the head's rows are
  judged on their own, against the head's own price at its depth - the
  median of its last three cycles alone there, so one slow cycle is not
  the price - and not at all while there is none; where rows copy beside
  the head, the lookup sits out a cycle whenever that price is missing or
  32 steps of the width old, the steps of a park included (a cycle alone
  in which the head drafts nothing at that depth counts as measured), and
  a park ends with that price measured anew, and with the plain step
  measured anew when the park measured none: that step's time is the
  plain price, not smoothed into the one from before the park. A head
  that loses beside a row that copies still
  parks; a parked head leaves the lookup drafting, and those cycles count
  the park down too. A row whose long
  copies fail is cut to 8 drafts, a row whose copies keep failing drafts
  nothing; both probe again. A copy longer than the depth a row was asked
  for runs as far as the row's logits processors hold still; what the
  lookup counts as drafted, and what its gate judges,
  is the part that ran. A
  row's index of its context is built at its first draft, not when the
  request is admitted: a request that waits for a slot holds its tokens
  only. The warm-up checks up to the lookup's cap
  and takes one row to its first cycle for the lookup and one for the
  head; without a head `--max-draft-tokens` sizes nothing. Its copies all
  hold, so it also takes a rejected draft back under the verify that will
  serve, whatever was drafted, at one row and at two: a model whose
  recurrent layers cannot is refused at start.
  `/health.speculative.proposer` reports both proposers, what each drafted
  and what held, `cap` the head's cap (`null` without a head, here and
  under `regulator`), `depth` 0 without a head and `max_depth` the widest
  block - the head's cap, or the lookup's beside it;
  `regulator.applies_to` names what the regulator judges (`null` for a
  lookup alone, with `rate` and `acceptance_by_position` `null`),
  `regulator.sources` the cycles each kind drafted in, per batch width,
  and `regulator.cost_ms.copies` the cost of the cycles with a copy, by
  the block that ran (`cost_ms.cycle` holds the head's own cycles).
  A proposer's `begin` may take the prompt's tokens (`tokens=`) and the
  position the prefix cache covered (`covered=`); one written without an
  argument is called as before, and a `begin` with `**kwargs` gets
  `tokens` only. The draft head, called without `covered` for a prompt
  longer than its history window, drops the stored history and logs a
  warning.

### Changed
- `/health.speculative` reports per batch width, which changes the form of
  fields 0.1.0a12 had. Under `regulator`, `depth`, `cost_ms.plain`,
  `parked`, `cooldown_left`, `parks`, `losses` and `reason` are maps by
  batch width (they were single values; the `parked` map also holds the
  widths that are not parked, so read its values), and `cost_ms.cycle` and
  `rate` are keyed by width, then depth. `parked` at the top is true while
  any width is parked, and stays true until that width has run its
  cooldown in steps of its own - plain steps, and the cycles a lookup
  drafts while the draft head is parked - also while rows of another
  width cycle; `reason` names the width (`batch width 2: ...`), `by_width`
  holds the state of each. `depth` at the top and the gauge
  `mlx_beam_speculative_depth` are the depth the regulator chose last for
  the draft head, at whatever width: 0 where it chose none - a plain step,
  every step of a parked width, and every step without a draft head; a
  chosen cycle that did not run (no row could draft) and the plain steps
  of a batch that the engine's `positions` verify holds back leave it as
  it was. A lookup
  drafts up to its own cap at any depth recorded there, 0 included.
  `mlx_beam_speculative_parked` follows the top `parked`: it is the draft
  head that parks, a lookup beside it drafts on.
  `tokens_per_cycle` counts per row of a cycle.
- The repository carries Claude Code project settings
  (`.claude/settings.json`) that switch off the attribution lines and
  session links an agent session would add to commits and pull requests:
  the default trailer carries an address `tools/check_identity.py`
  refuses. `.claude/settings.local.json` and `.claude/worktrees/` are
  ignored by git.
- `tools/check_content.py` loads under Python 3.9, so the `content` hooks
  run with a system `python3` of that version.
- The vendored mlx-lm moves from `dcbcf78` (2026-09-12) to `3c5fda5`
  (2026-12-01, 26 commits after mlx-lm 0.32.2), and the floor of mlx from
  0.32 to 0.32.4, for two reasons: quantized expert layers pass a
  `global_scale` to `mx.gather_qmm` (from 0.32.3 on), and the block
  kernels of `--exact-verify kernels` from the vendored mlx-vlm (below)
  give the bytes of MLX's own kernel from 0.32.4 on; with 0.32.3 they do
  not (195 734 of 414 720 output elements differ on a 512-to-64 layer,
  2026-12-06, M4 Pro). What changes with it, each point checked on tiny
  random-weight models or a toy tokenizer, none on a real checkpoint:
  - Model types that load now. `bailing_hybrid`, `flint`, `mistral4`,
    `muse_spark`, `olmo_hybrid`, `qwen4_exp` (Qwen3.8-Flash-Next) and
    `spark2_5` decode as text with the tokens of the model's own forward,
    alone and beside a shorter row in a batch (`muse_spark` with Metal
    only: mlx-lm runs its attention through Metal kernels and has no
    other path). `minimax_m3_vl` does so alone; in a batch, a row whose
    padding is not a whole number of the model's key blocks picks other
    blocks than alone (mlx-lm's own batched forward does the same), so its
    answer can depend on what shares the batch.
    `deepseek_v41` is refused when the engine starts: its cache has no
    batched form. `prism_hadamard_qwen35` is in the tree and was not run.
    Beyond text decode these types are not checked. On `olmo_hybrid` the
    block verify of speculative decoding is refused at start, because its
    gated delta layers do not record what a rollback reads; `qwen4_exp`
    speculates as the Qwen4 MoE entry under Added says.
  - Gated delta models (`qwen3_5`, `qwen3_5_moe`, `qwen3_next`): the
    logits are not bit-identical to those under the old pin. mlx-lm #1896
    scales the epsilon of the query and key normalisation; on tiny
    random-weight models of `qwen3_next` and `qwen3_5` the difference was
    of the order of 1e-4 in float32 and 1e-2 in float16, with the same most
    likely token at every position.
  - `mistral3` with a Mistral text model: the context length is 131072
    when the checkpoint's text config names none, where it was unknown.
    `/health` reports it, a request that does not fit is refused and a
    larger `--max-context` is lowered to it.
  - `[THINK]` and `[/THINK]` in a vocabulary are known as a pair of
    reasoning markers. The block between them is routed as reasoning when
    the chat template takes the reasoning switch or opens the block in the
    generation prompt. A template that only names the pair (around the
    thinking of a past message) changes nothing, and neither does a
    checkpoint rendered through mistral-common, which has no template
    text: `capabilities.thinking` stays false and the block stays in the
    answer text.
  - A chat template that writes `<think>` where the vocabulary has no such
    token: the markers are read from the template text and are several
    ordinary tokens. When the template takes the reasoning switch, or the
    generation prompt it renders ends inside the block, the block is
    routed as reasoning, where it was answer text. In the second case
    there is no switch, and a request with thinking off is refused, where
    it was accepted. A template that only names `<think>` changes nothing.
  - A template that tests `thinking is defined` and has no
    `enable_thinking` gets the request's reasoning switch as `thinking`,
    and `/health` reports the switch as `template`. With `<think>` in the
    vocabulary such a template had no switch, and a request with thinking
    off was refused; it is answered now.
  - Qwen's XML tool calls: a parameter whose schema names no type at all
    is read as JSON when its text is a list or an object; it stayed a
    string. A parameter whose schema admits a string - `type` string, a
    string branch in `anyOf` or `oneOf`, or an `enum` with a string value -
    stays a string, as before.
  - A checkpoint that names no tool parser gets `pythonic` when its
    vocabulary holds `<|tool_call_start|>` and `<|tool_call_end|>` and its
    chat template names neither, and `minicpm5` when its template writes
    `<function name="` and `<param name="`. Such a checkpoint had no
    parser, and its calls were answer text.
  - XTC without a seed draws once per row, where one draw decided for
    every row of a batch step.
  - Top-p sums the probabilities in float32 for every logit type. For a
    model whose logits are bfloat16 or float16 the kept set can differ by
    a few tokens at the cut, so a seeded answer can differ from the one
    the old pin gave: at top_p 0.95 the set differed in 71 of 200 random
    rows of 257 bfloat16 logits and in 9 of 200 float16 rows, in no
    float32 row (2026-12-05, M4 Pro).
  - `--exact-verify kernels` refuses a model whose attention has a sparse
    path switched on (`deepseek_v32`, `glm_moe_dsa`, `qwen4_exp`): from a
    context length on, mlx-lm now runs a block of such a model outside the
    attention function the exact kernels replace. The server stops before
    the download and names the flag (see `--exact-verify` under Changed).
- The vendored mlx-vlm files move from `1ecf1ec` (v0.7.1) to `d3effe6`
  (v0.8.3, 2026-12-04): the exact-verify kernels in the core package and
  the towers in mlx-beam-vision. Upstream's repository is
  `Neywa-Labs/mlx-vlm` now. What changes with it, each point checked on
  tiny towers and single layers with fixed weights (the three repairs are
  under Fixed). On a real checkpoint of each of the five tower families
  all image checks but one pass, and the one that fails (Granite Vision,
  two images in one message) gives the same answer without the update.
  - The towers of Gemma 4 (E-series), Granite Vision and Mistral 3 give
    the same bytes as under the old pin. The Qwen3-VL tower (Qwen3-VL,
    Qwen3.5, Qwen3.8) gives other bytes in float32 and in bfloat16, by
    rounding: its patch embedding is a matrix product where it was a
    convolution. At the width of Qwen3.5's tower (random weights, four
    layers, 2026-12-06, M4 Pro), about one patch-embedding output in 7 000
    to 10 500 differs, by at most 0.008, and most features differ after the
    four layers, by at most 0.05 in bfloat16 and 2e-5 in float32 on
    features up to 6.
  - The Qwen3-VL tower takes the vision type names of Qwen4 (`qwen4`,
    `qwen4_vision`, `qwen4_moe`, `qwen4_moe_vision`).
- Two tests keep their token ids inside the vocabulary of their tiny
  model. A lookup past the embedding table reads memory that is not the
  table's: on the GPU the test went on with arbitrary rows, on the CPU
  backend it could end the test process with a segmentation fault.
- A proposer keeps its own `depth`; the draft head is asked for the depth
  the regulator picks, up to `max_draft_tokens`, as before, whatever its
  own `depth`, and `/health.speculative.proposer` gives the head's
  `depth` as that cap. A proposer
  needs a `kind` for the regulator to pick a depth for, or `free_depth` to
  draft on its own, then with an int `depth` of 1 or more (a bool is no
  depth); one with neither, or with `free_depth` and no such depth, is
  refused by name when the engine is built or the proposer is set. The
  proposer is set before the engine starts: the warm-up's checks are for
  the one it finds, and setting `speculator.proposer` after the start
  raises `ValueError`.
- `--exact-verify` takes `auto`, its new default: `auto` runs the block
  verify on every model, and `/health.speculative.exact_verify` and the
  log name the setting beside the verify it picked
  (`/health.speculative.mode`). A model whose recurrent layers the warm-up
  finds cannot take a verify block back is refused at start under `auto`
  as under `off`. `off` forces the block verify;
  `/health.speculative.exact` reports the warm-up's measurement; its
  `block_equals_positions` is false where the block forward differs from
  one-token forwards.
  `/health.speculative.active` is true while a proposer runs, and the
  `mlx_beam_speculative_*` metrics are rendered only then.
- `--exact-verify positions` is no longer a choice of the server; an
  engine built in Python still takes `exact_verify="positions"`, the
  reference the tests hold the other verifies to.
- `--exact-verify kernels` runs its kernels in every batch, with no check
  at start and no fall-back to the block verify: the warm-up measures
  nothing of them, and `/health.speculative.exact` is
  `{"path": "kernels", "installed": ...}`. A model whose attention takes
  a sparse path the kernels do not reach is refused at start, before the
  download; a flag of `1` in `config.json` switches the path on as `true`
  does. A `config.json` that the model's class cannot read stops the start
  with the reason. A second engine under `kernels` on a model that an
  engine serves is refused at start.
- A key in `chat_template_kwargs` sent as `null` counts as not sent: it
  replaces neither a default from `--chat-template-args` nor the switch
  or effort word the request sends at the top.
- The package has no `dev` extra: the development tools are the `dev`
  dependency group, which `uv sync` installs together with the image
  package, and `uv run pytest` runs the tests of both packages.

### Fixed
- An image sent to a server that refused its vision provider for the
  model (`/health.vision.refused`) was a 400 that asked for the `vision`
  extra, though the extra was installed. The 400 names the reason the
  provider was refused, on chat completions, Messages (with
  `count_tokens`) and Responses; on chat completions and Responses its
  code is `unsupported` (it was `extra_not_installed`).
- A Muse checkpoint whose `tokenizer_config.json` names mlx-lm's tool
  parser `muse_spark` failed at load: the tree had no parser of that name
  (mlx-lm 0.32.2 and later write the name into a conversion). It loads,
  and its calls are read by the ATEM parser that types a value by the
  tool's schema, as for a checkpoint without the name. mlx-lm's own parser
  reads every value as JSON, which changes a string argument that holds a
  number and fails one that holds JSON text.
- MiniMax XML tool calls: a parameter whose schema allows null came out
  as null whatever its text was, and the words `none` and `nil` became
  null for a parameter that does not allow it, which failed the schema
  and left the call in the answer text. `none` and `nil` are null only
  where the schema allows null, and every other text keeps its value.
- Pythonic tool calls (`[f(a=1), g(b=2)]`): a list of several calls was
  read as one call that carried the arguments of all of them. Every call
  is read.
- A tool call with a number JSON cannot carry in its arguments (`NaN`,
  an infinity, also inside a list or an object) came out with `NaN` or
  `Infinity` in them, which is no JSON. Some values ended the request
  instead: a number past a float's range in the `qwen3_coder` and
  `minimax_m2` markups, and in most markups an integer of more than 4300
  digits or a value nested deeper than Python's JSON reader goes. Such a
  call goes back as text.
- A client's stop string whose start repeats (`\n\n`, `###`, `  x`), or
  that begins where another stop string or a marker ends, could leave
  part of itself in the answer (`\n\n` as two line breaks left one
  behind) or all of itself and the next character, repeat text, and end
  the answer or a reasoning block where the text did not hold a stop
  string or a marker: the text held back for it at the end of a token
  was matched twice.
- A conversation with a past tool call was refused with "the chat
  template rejected the messages" for a checkpoint rendered by mlx-lm's
  DeepSeek V3.2 renderer (`chat_template_type` `deepseek_v32`): the
  renderer read the arguments as JSON text, and the API hands them over
  as an object. It takes both, and it ignores a `chat_template_kwargs`
  name it does not know, where it refused the request.
- Gemma 4's encoder-free models (12B and up) did not see their images
  since 0.1.0a10: the patch embedder's features were handed to the text model as they
  were, and that model multiplies every input embedding by sqrt(hidden),
  so the image tokens entered the trunk about sixty times louder than in
  the reference implementation and the model answered as if no image
  were there. The features now go in divided by that scale, as the
  E-series tower's already do.
- The reasoning budget knew no tool-call marker: a call written inside a
  think block (a family with a marker of its own, tools on offer) was
  counted as reasoning up to the block's end marker, and the forced close
  could land inside the call (since 0.1.0a1; the count in
  `usage.reasoning_tokens` since 0.1.0a12). The opener now ends the block
  for the budget as it does for the text: nothing is forced inside a call,
  a tool opener the model began when the budget ran out is written to its
  end while each next token is the model's first choice (up to the
  opener's length less 2 tokens over the budget), the count stops at the
  opener (its last token and the call are not counted), and an end marker
  outside a block (after such a call, or without an opener) is cut like a
  stray marker - shown only when the reasoning is not routed apart and the
  block's opener was shown; the raw completions endpoint keeps it. A tool
  opener written
  in place of a channel's label (Gemma 4) is a call too; before, the call
  was not read, and without a budget the rest of the response was lost
  from the answer. With the reasoning not routed apart, the opener of a
  block the prompt opened and the model left by a call at once came out
  later, behind the answer at a stop word; it now stays out, like the
  block.
- A prompt that ends inside the head of a label (Harmony's
  `<|channel|>final` before `<|message|>`) was an open think block to the
  budget: the answer was counted as reasoning, closed by force under a
  small budget, and the request refused when the close did not fit what
  it left (at a budget of 0) or the answer's reserve (since 0.1.0a3 for
  the budget, 0.1.0a12 for the count). The budget now starts in the head,
  pays nothing for the prompt's part and judges it at its end as the API
  routes it: an answer's or a tool's head opens no block and needs no
  room for a close; a head that means reasoning and leaves no room is
  closed at its end and counts what it holds - nothing when even that
  does not fit - like a channel or recipient the budget could not mask;
  the room such a request must leave is the label's end and the close.
- Text the automaton held back before a label's opener (a `<` before
  `<|channel|>` or ` to=`) was folded into the label: `analysis` read
  `<analysis`, the think block came out as the answer, Muse's `self` as a
  tool (since 0.1.0a3). The held text is the answer's, the label begins
  after the opener. For a family whose opener is plain text at the
  message's frame (Muse), text at the frame makes a ` to=` after it and
  its recipient answer text, as the budget already reads it; before, the
  text after such a recipient was routed as reasoning or as a call that
  the budget did not count.
- A stop string that ended the output at the opener of a channel the
  reasoning budget closes at once (Gemma 4) dropped the text held back
  before the opener (since 0.1.0a12). The output is now the same as
  without a budget.
- Muse Glimmer got the positions of an image that is not square wrong
  since 0.1.0a5: the tower resampled its position table with height and
  width in order, and the reference implementation - so the trained
  checkpoint - takes them in each other's place. The features of such an
  image differed from the reference (by up to 0.96 on a tiny tower, where
  the largest feature is about 2); a square image was not affected. The
  tower has the reference's order now.
- A Qwen3-VL tower whose position table a conversion quantized gave
  wrong features since 0.1.0a10, the first release that loads a quantized
  tower layer: the weights that mix the four table rows around a patch
  were cast to the packed table's integer type, so every fractional
  weight became 0 and a patch between rows got no position. The weights
  keep their fractions. A tower with a float table was not affected.
- `--exact-verify kernels` did not keep its kernels for a model with 4- or
  5-bit layers on MLX 0.32.4 and later, since 0.1.0a5: the block kernel
  added up the input row in the input's 16-bit type, and from 0.32.4 on
  MLX's single-row kernel gives the bytes of a float32 sum. On a
  512-to-64 layer, 195 464 of 414 720 output elements differed from
  single-row calls (2026-12-06, M4 Pro, mlx 0.32.5, blocks of 2 to 12
  rows, groups of 32 and 64; the same picture with 0.32.4, none with
  0.32.3); 8-bit layers were bit-equal. The check at start saw the
  difference, the engine ran the plain block verify instead, and
  `/health.speculative.exact` said so. The kernel adds in float32 now and
  no element differs with mlx 0.32.4 and 0.32.5: a 4-bit 9B checkpoint
  with a bundled draft head is bit-equal under the kernels now, where it
  fell back to the plain block verify before (2026-12-06, M4 Pro, mlx
  0.32.5).
- A request that ended on its stop or length limit inside a verify block
  counted the drafts the target accepted after its last token, which it
  never committed (`/health.speculative` since 0.1.0a4, the depth
  regulator since 0.1.0a5; in 0.1.0a12 for a request alone): `accepted`,
  `acceptance` and `tokens_per_cycle` came out too high, and the regulator
  counted those drafts as saved, also where it judges whether a cycle
  lost, and took a refused draft after the last token as a verdict on its
  position. Only the drafts a request commits count as accepted now, and
  the regulator takes no verdict on the position after its last token; a
  draft verified after a request's end still counts as drafted.
- Muse at a reasoning budget that holds no block wrote its reasoning as
  the answer (since 0.1.0a12): the budget closed the head at once and set
  the model at the answer's opener, where this family keeps reasoning.
  The smallest block takes 3 tokens; a budget below that came from a
  bound of 0, 1 or 2 in the request, from such a server default, or from
  the answer's reserve when it left the request's limit no room. Such a
  request is now refused with a 400, as `enable_thinking: false` is on
  this family; a server default of 1 or 2, which no switch lifts, is
  refused at start unless the template opens the block itself. The error
  names every cause and a change for each, under the name the surface
  reads first (`max_completion_tokens`, and `max_reasoning_tokens` on
  chat and Responses); a request with the changes made is served. When
  the context is what leaves no room, also a context too short for the
  reserve alone, its code is `context_length_exceeded`; a server context
  in which no prompt leaves that room is named with the server's
  `--max-context` and `--min-response-tokens`. The refusal of thinking
  off names the same bound, at 3 or more. On a server with
  `--min-response-tokens 512`, a request to Muse that sets no
  `min_response_tokens` of its own needs a limit of at least 520.
- Muse's answer could get one token less than its reserve (since
  0.1.0a12): the opener ` to` of a reasoning block counts as neither
  reasoning nor answer and was not set aside, so under a reserve, a
  budget the reserve set was one token too large. The reserve now begins
  after the opener and the close's tail, in the request's check and the
  engine's admission alike.
- A request that needed a prefill got no prefill call for as long as
  requests arrived whose whole prompt came from the prompt cache: every
  prefill turn handed one of those to decoding and returned. With
  `--kv-bits` the waiting request's cache also kept the restored prefix of
  each of them allocated, and under sustained load the worker died with
  `[metal::malloc] Resource limit (499000) exceeded.` After two such
  turns the next one admits nobody, and the waiting request gets its
  call; `/health` counts these calls in `prefill_starved_calls`. The
  requests that arrive meanwhile pay for it: when they come one at a time
  and all from the prompt cache, every third waits one prefill call longer
  for its first token (a call takes at most `--prefill-slice` tokens of
  text, or runs to the end of an image block). With `--prompt-concurrency`
  3 or more and short prompts among them, one can wait more than one
  prefill call longer, and a call that admits nobody can run at a short
  prompt's width or hand prompts over without a prefill.
- `prefill_starved_calls` also counted guarded calls that ran no prefill:
  calls that only handed finished prompts over to decoding
  (`--prompt-concurrency` 3 or more) and calls the prefill valve held back
  for memory. It now counts the guarded calls that ran.
- `--kv-bits` on a model none of whose layers takes a quantized KV cache
  (a recurrent model, or one that keeps a pair of caches per attention
  layer) started and applied the bits to no layer. The start now stops
  with the sentence the other KV refusals use, naming the layers and why.
- A system entry of the prompt cache held the key buffers of the whole
  conversation it was cut from when a layer of the model keeps several
  caches (`deepseek_v32`, for example): the buffers inside such a layer
  were not cut to the entry's own tokens. They are cut now.
- `/v1/responses` with `reasoning.effort` `none`, `off` or `false` kept
  the effort settings of `--chat-template-args` (`reasoning_effort`,
  `reasoning_strength`, `thinking_budget`): the template got them beside
  the switch that was off, or beside the request's own
  `enable_thinking: true`. They are dropped now, as
  `/v1/chat/completions` drops them.
- A start from a repository id resolved it twice: the prompt format was
  chosen from the files of one resolution, the weights and the tokenizer
  were loaded from another, so a repository updated during the start
  could be served with a format chosen for another revision. The prompt
  format, the weights, the tokenizer and every file the start reads after
  the flag checks now come from the commit whose `config.json` the flag
  checks read.
- A draft head or another file that a checkpoint names beside its weights
  was downloaded from the newest revision of the repository, not from the
  revision of the weights: when the repository changed during the
  download, the start could fail, because these files and the weights
  were in two snapshot folders. These files now come from the revision of
  the weights.
- `enable_thinking` sent as a word other than `true` or `false`, such
  as `"no"`, `"off"` or `"0"`, or as a number other than 0, switched
  thinking on. The usual words (`true`/`false`, `yes`/`no`,
  `on`/`off`, `1`/`0`, `t`/`f`, `y`/`n`, in any case) and the
  numbers 1 and 0 (also as 1.0 and 0.0) are read as the switch now; a
  `null` is the same as no field, and any other value is a 400 that
  names the field.
- With `--reasoning-field none`, a think block that the prompt opened
  showed its opener in the content when the model began a tool call that
  it wrote as plain text over several tokens: the call was parsed, the
  opener stayed; a stop string that ended the answer before any text of
  the block showed the opener alone, and one in the token of a call's
  opener showed it with an end marker the model did not write. The opener
  now goes out with the block's first text or its end marker.
- With `--reasoning-field none` and on `/v1/completions`, a block's end
  marker (`</think>`, Harmony's `<|end|>`, Muse's `<|eom|>`) that came in
  one token with a stop string the text finds was missing from the text:
  `<think>plan</think>` came out as `<think>plan`. The end marker now
  stays, as when the stream ends behind it.
- A stop string that began in or before a block's end marker let its own
  text out when another stop string ended behind the marker in the same
  token: with the stop strings `k>abX` and `X`, `</think>abX` left `ab` in
  the answer. The text now ends where the stop string that completes
  first begins.
- A tool call whose end marker came in one token with a stop string the
  text finds counted as cut off: it got no repair, and a call the parser
  refused went back as text without its end marker. It now counts as
  closed.
- With `--reasoning-field none`, a gpt-oss (Harmony) or Muse label that
  named a tool and came in several tokens went to the content piece by
  piece, although the call was parsed: the content held the channel opener
  and the call's header, and `logprobs.content` their tokens. Such a label
  is now held until its end shows where it goes; a call is parsed and not
  shown, any other label goes out as the model wrote it.
- Text that gpt-oss (Harmony) or Muse writes at the start of a message,
  before any channel or recipient, went to the message content, but the
  log probabilities of its tokens were missing from `logprobs.content`.
  They are there now.
- Under speculative decoding, every sampled request without a `seed` drew
  its random noise from the same seed, 0, so two equal requests often gave
  the same text. Each such request now draws a seed of its own.
- When a prompt brought 8192 new tokens or more after a prefix-cache
  hit, the draft head resumed the stored history and then took only the
  last 8192 positions of the prompt: the positions between the two were
  missing from its history. A stored history that ends at or before the
  start of the window is now dropped, and the head starts from the
  window as a fresh head does. A checkpoint one token into the window
  keeps the hidden state of that token, so a head that resumes there
  also has the first pair of the window.
- When a stop string ended the output and only its text matched (not the
  token ids), the last token and the tokens held back for the stop string
  were missing from the log probabilities: from `/v1/completions`, and
  from `logprobs.content` where part of a token's text came before the
  stop string. All of them are there now.
- The reasoning budget could close the block in the middle of a
  character the model wrote in several tokens: the character was lost
  from the reasoning, and stayed as U+FFFD when the first token of the
  forced close was a stop string. The close now waits until the character
  is whole, so the reasoning may take up to 3 tokens over the budget; the
  answer keeps its reserve. `beam serve` reads the vocabulary for this at
  the start and stops when no token of one byte can continue a character.
- With a byte-level BPE or a SentencePiece vocabulary, a byte the model
  wrote that starts no character (a lone continuation byte) was dropped
  from the reasoning when the forced close came right after it, as if the
  close had cut a character. It now stays as U+FFFD.
- After a forced close, or at a budget of 0, a think opener of several
  tokens without a label (XTML's `<|open|>think<|sep|>`) was cut before
  its last token, and the part the model wrote stayed in the answer. The
  opener now goes through and the block is closed at once; it counts no
  reasoning. A row with such an opener decodes without drafts once the
  budget holds no further block.
- After a failed start, a timed-out start or a stop under
  `--exact-verify kernels`, the exact projection classes stayed on the
  model the engine was given. The engine now takes back the classes it
  put in when its worker ends and keeps the ones the model had before;
  `/health.speculative.exact.installed` then counts what is left.
- A start that timed out raised `EngineDead`, but its worker went on and
  served. The worker now ends at the end of its warm-up, also when the
  timeout runs out while it waits for the lock of the prompt cache on
  disk, and never turns ready.

## [0.1.0a12] - 2026-11-05

### Changed
- The adversarial-draft test derives its draft token from the model (a
  token outside the target's top-k at every position the verify compares)
  instead of assuming token 0, and counts acceptances from after the
  warm-up.
- `usage.reasoning_tokens` (`completion_tokens_details` on chat completions,
  `output_tokens_details` on responses) is what the reasoning budget
  counted, carried per token from the engine; the text assembler no longer
  keeps a count of its own. Four cases change: a labelled head the stream
  leaves before its end (Harmony's channel, Muse's recipient) counts nothing
  where it counted its tokens; a stop word that ends the stream inside a
  think block counts its last token; a prompt that ends inside the head of a
  label that opens the answer or a tool call (Harmony's `<|channel|>final`
  before `<|message|>`) counts what follows up to the end marker, as the
  budget does; and a tool call written inside a think block counts, with the
  text after it, up to the block's end marker. The raw completions endpoint
  runs no budget and reports 0.

### Fixed
- Messages: a user message with a text, image or thinking block before a
  `tool_result` block was accepted and passed to the renderer as user then
  tool, which mistral-common and the Devstral template refuse and a Gemma
  4 template drops silently; it is now a 400 that names the block, as
  Anthropic answers it - tool results come first, text and images after
  them.
- A Qwen3-VL-MoE checkpoint without a processor file was refused:
  transformers names its processor and video processor but maps no image
  processor to the type, and the vision tower refused the type before the
  processor was built. The loader now takes the dense sibling's image
  processor, which that processor is built with, the tower accepts the
  type, and a refusal names the part that is missing. A dense Qwen3-VL
  checkpoint whose vision config carries transformers' type name
  `qwen3_vl_vision` was refused the same way and is accepted now.
- Gemma 4: with a reasoning budget of 0 the opener `<|channel>` was masked,
  and a model that opened a channel anyway wrote its head without the
  opener - `thought`, a line break and `<channel|>`, or `<channel|>` alone -
  as answer text (since 0.1.0a1). For this family the budget now lets the
  opener through and closes the block at once, every time; such a block is
  no reasoning: `usage.reasoning_tokens` stays 0 and nothing of it reaches
  the answer. A stray end marker in the answer is cut like the structural
  markers of the other labelled families. The raw completions endpoint
  keeps what was cut.
- Muse: the reasoning budget read ` to=self` anywhere in an answer as the
  start of a think block, so an answer that wrote it (code with `to=self`)
  was counted as reasoning and closed by force when the budget ran out;
  `=self` was masked after every ` to`, and a recipient written as ` to`
  `=` `self` opened a block the budget did not count (since 0.1.0a7). The
  budget now takes the recipient only where the family puts one - right
  after `<|start|>assistant` - in every form the vocabulary writes it,
  routes it as the text automaton does (`self` is reasoning, `user` the
  answer, any other name a tool), and counts what `usage.reasoning_tokens`
  counts. A recipient that means reasoning while no block fits is no
  longer masked: the block is closed at once at the head's end and counts
  nothing, as a Gemma 4 channel is; a recipient that names a tool or the
  answer is never touched.
- A request that switched thinking on (`enable_thinking`, an effort word,
  Messages' `thinking.type` enabled) without a budget of its own inherited a
  server `--max-reasoning-tokens 0` and ran without thinking, silently; the
  request's switch now lifts the server's 0 - a server budget above 0 stays
  the bound, and a budget in the request beats both.
- Responses and Messages: a refused `reasoning.effort` or
  `reasoning.max_tokens` was reported under the chat field names, Messages'
  `thinking.budget_tokens` as `budget_tokens`; the messages and `param` now
  name the field of the surface.
- A value below a floor was reported as `between 0 and None` on every
  surface; it now says `at least`.
- Responses: an effort word now lifts a server default that switched
  thinking off, as it does on chat completions.
- A refusal of thinking off that comes from the server's default says so and
  names the switch that turns it back on; an error inside a Responses
  stream, before or after the first token, ends with `response.failed` and
  an `error` event that carries `type` and `sequence_number` like every
  other event, and a stream that fails before its first token still opens
  with `response.created` and `response.in_progress`, as the OpenAI SDK's
  stream helper expects.
- mistral-common below 1.11.1 refuses a tool turn followed by a user
  turn, the sequence an Anthropic-style client sends after a tool result
  with text; with transformers 5.17.0 to 5.20.1 an installation below
  1.11.5 did not load a tekken checkpoint at all. The dependency floor is
  now 1.11.7 in both packages - the version transformers' tekken backend
  requires - and the combination mistral-common 1.11.7 with transformers
  5.17.0 is tested through the renderer.

## [0.1.0a11] - 2026-10-11

### Fixed
- The 400 for thinking off on a model that cannot switch it names the
  fields of the surface the request came in on - `thinking.budget_tokens`
  on `/v1/messages`, `reasoning.effort` and `reasoning.max_tokens` on
  `/v1/responses` - and advises an effort level only where the chat
  template takes one.
- Image requests to a Pixtral tower failed with a stream error: arrays the
  tower builds while it loads are now evaluated when it loads, as are the
  ones a draft proposer holds beside its parameters.
- A checkpoint rendered through mistral-common streamed its text through
  the BPE detokenizer whenever a `tokenizer.json` with a ByteLevel decoder
  lay beside `tekken.json` (the published conversions carry one): text
  beyond ASCII came out as U+FFFD or stray control bytes, a response could
  end in a 500 (`KeyError`) at its final flush, and logprob bytes were
  wrong the same way. The engine now decodes from the tokenizer's own byte
  pieces; `/health.template.detokenizer` names the detokenizer in use.
- Tool calls on the mistral-common renderer were given ids in the OpenAI
  form (`call_` and 24 hex digits), which mistral-common's validator
  refuses on the next turn for tokenizer versions v3 to v11 (they take
  nine characters of a-z, A-Z, 0-9), so a tool loop failed at its second
  step with a 400. A fresh id now has that form, ids a client sends in
  another form are mapped to it when the prompt renders (per turn, the
  same for a call and its result; a call's valid id stays, a result's id
  that answers no call of the turn is mapped whatever its form), and a
  `[CALL_ID]` the model writes is read.
- Prefilling an image block beside other prompts (Gemma 4's encoder-free
  models, since 0.1.0a10) went wrong in three ways. A prompt padded for
  the call over another prompt's block reported the call's width as its
  own progress and filed its checkpoint under a position it had never
  reached, so a later prefix hit assembled states of different positions,
  a text-only prompt beside an image prompt as much as any other. The
  width of a call over several blocks was settled in one pass over the
  rows, so a block of an earlier row could still be cut by the growth a
  later row caused. And the growth to a block's end came after the
  prefill valve had decided, so under memory pressure exactly the large,
  uninterruptible call the valve should hold back went through. Progress
  is now per row; the width is the fixpoint over every block of every
  row; and the valve decides before the block rules: a call stops at the
  next block's start, grows to a block's end only when the valve has room
  for the grown call, and a prompt whose block does not fit beside the
  others waits outside the batch - in arrival order, a waiting prompt
  behind a blocked one may pass it - until it fits alone, or is refused
  after the stall rounds when it never does. `/health.prefill_valve`
  counts the block stalls and the parked prompts. A prompt boundary
  inside an image block, and a prefill call that would end inside one,
  are refused instead of cutting the block silently.
- A prompt the prefill valve held back while other requests were
  decoding could be refused with a 400 as soon as the last of them
  finished, before any prefill call had seen the memory that request
  frees (since 0.1.0a5): rounds counted towards the refusal while
  something still decoded or the prefix store was still giving up
  entries. Only rounds with nothing decoding and the store empty count
  now.
- A request with images that failed inside the engine while its prompt
  was prepared (the vision tower, the image positions) was answered 400
  since 0.1.0a5, as if the client had sent a bad image, and the server
  log said nothing. It is now a 500 with its traceback in the log; one
  that is not already a `RuntimeError` is wrapped and names the stage -
  the tower, the positions, the output. A request the template, the
  processor or the renderer refuses stays a 400, and the log names the
  error's type; when one of them fails with another type, the 400 names
  which of them. A modality frontend reports a refused request as
  `ValueError` (or Jinja's `TemplateError`); anything else it raises is
  a server error.
- A request with an image part that the chat template drops from the
  prompt is refused before the processor and the vision tower run,
  with a 400 that says how many image placeholders the template placed
  for how many images. Until now the images went to the processor
  anyway, and the mismatch surfaced later, with a reason that depended
  on the model.
- A hybrid model prefilled the conversation again from its start (from
  the last stride checkpoint, in a long one) on every turn after an
  image: a request with images claimed no boundary, so the entry's
  checkpoint sat at the prompt end - behind the point the next
  round agrees with when the template renders the finished answer
  differently from the prompt that asked for it (Qwen3.5 with thinking
  off). The start of the generation prompt, which the vision frontend
  locates, is the boundary now, as it is for text since 0.1.0a9; the
  recurrent layers resume from there. One checkpoint more per image
  request for recurrent and sliding-window models, none for plain
  attention without a draft head.
- `--allowed-origins` only ever decided which pages may read the answers
  (0.1.0a7 described it as naming the pages that may call the server);
  the request itself ran for any page, so without a key (on loopback, or
  with `--skip-api-key`) any page in a browser could start generation. A
  request whose `Origin` is not on the list is now refused with 403
  (`origin_not_allowed`), the preflight included; requests without an
  `Origin` header are unaffected.
  Clients that send an `Origin` of their own - browser extensions,
  Electron apps, proxies that forward the browser's header - must be
  listed; one that sends `Origin: null` (a page opened from a file or in a
  sandboxed frame) is admitted only by `*`. `null` and empty entries are
  refused at start.
- In a batch, a sliding-window layer could hide a prompt's oldest key in
  the window from it: once the window was full, a one-token call made
  the next call of several tokens mask that key out for a prompt that
  shared its batch with a longer one, and its keys and its answer then
  differed from a run alone (since 0.1.0a1; every model with
  sliding-window layers, among them Gemma 4, gpt-oss and Muse). The mask
  now trims what the cache trims.
- The processor 0.1.0a10 builds for a checkpoint without
  `preprocessor_config.json` failed under transformers 5.19, which names
  the video processor per backend, so such a checkpoint of a family with
  a video processor (Qwen3-VL, Qwen3.5, Gemma 4, Muse Glimmer) still
  came up without vision: the loader passed that mapping on as a class
  name. The video processor is now picked like the image processor.
- A checkpoint whose `processor_config.json` has no block for one of the
  parts its processor class takes (the files of Gemma 4's encoder-free
  models - the 12B and up - and of Muse Glimmer have none for the video
  processor) came up without vision since 0.1.0a5: transformers refuses
  such a file, and the loader passed that on. The processor is now put
  together from the file - every part the file describes as transformers
  loads it, only the missing one from the model and the class defaults,
  the tokenizer, chat template and top-level values the checkpoint's;
  `/health.vision.processor.built` names the parts that were built.
- Muse Glimmer's 8-bit conversions were still refused since 0.1.0a5:
  their projection to the text width is one bare linear, a part of its
  own, and the loader swapped only the children of a part for their
  quantized form, never the part itself, so its packed tensors did not
  fit. A part that is itself a packed layer is now loaded as such.
- A checkpoint whose `model.safetensors.index.json` belongs to another
  conversion of the model (it names shards that are not there, or none
  of the tower tensors it names is in the shard it points at) came up
  without vision since 0.1.0a5: the loader followed the index and found
  no tower. Such an index is now dropped whole and the tower read from
  the `model*.safetensors` files whose headers list its tensors;
  `/health.vision.tower.index` says `followed`, `stale` or `none` (no
  index).

## [0.1.0a10] - 2026-10-04

### Added
- Checkpoints that ship `tekken.json` instead of a chat template (every
  official Mistral release) render through mistral-common: system
  prompt, tools, tool calls and results, and the images of a Pixtral
  tower as the model was trained with. The tool-call parser comes from
  the vocabulary; `/health.template.source` says `mistral-common`. A
  checkpoint that carries a template beside tekken.json renders through
  mistral-common too, the template left aside. mistral-common is a
  dependency of the core, its image part one of the vision package.

### Changed
- The site and the README list the extras (vision, audio, convert,
  structured, GGUF, images) as a feature group of their own, with the
  state of each; the install block serves a model right away.
- `NOTICE` names no vendored component any more: `VENDORED.md` is the
  one list of what is vendored, with upstream, commit, license and local
  changes, and ships in the wheel beside `LICENSE` and `NOTICE`. The CI
  checks that every vendored tree is a listed part with its license file.

### Fixed
- Gemma 4's encoder-free models (the 12B and up) came up without vision
  since 0.1.0a5: their image tokens attend to each other both ways in the
  text model's sliding layers, and the trunk applied no such mask, so
  the vision package refused them with that reason. The trunk now takes
  the block ids of a prefill call and masks the sliding layers as the
  reference does (full layers stay causal); the prefill keeps an image's
  span in one call, growing past the slice when it must, and right-pads
  the other rows for that call. The family's patch embedder replaces the
  tower; `/health.vision.family` says `gemma4_unified`.
- An official Mistral checkpoint (`tekken.json`, no chat template) could
  not be served since 0.1.0a1: the engine rendered through Jinja only,
  and `--use-default-chat-template` would have given ChatML, not
  Mistral's format. See mistral-common under Added.
- The vision package refused any checkpoint whose tower, projector or
  adapter weights are quantized (every 8-bit conversion of Granite Vision
  and Muse Glimmer): the server came up without vision and image requests
  got a 400. Quantized layers are now loaded as such, with the bits and
  group size the tensors themselves imply; `/health.vision.tower.quantized`
  says so.
- A checkpoint that ships no `preprocessor_config.json` (the conversions
  under `mlx-community` leave it out) was refused at load since 0.1.0a7.
  The processor is now built from the model: transformers' own classes
  for the model type, patch and image sizes, merge size and the image
  token from `config.json` and the tokenizer, the class defaults only
  for what the model does not say (mean, std, pixel bounds);
  `/health.vision.processor` lists where each value came from.

## [0.1.0a9] - 2026-10-04

### Added
- A models page on the site: one row per model family with what the
  engine does for it (architecture, thinking, tool calls, vision, draft
  head), each mark explained on hover. The landing page and the README
  list every feature with its state; the configuration page shows the
  lead of each description with the full text on hover, one parameter per
  row.

### Fixed
- A model that thinks but cannot be told not to - its chat template has
  no switch and its answer cannot be opened in the prompt either (Muse)
  - refuses `enable_thinking: false` and `reasoning_effort: none` with a
  400 that points at `reasoning_effort: low` and `max_reasoning_tokens`.
  Before, the answer was opened in the prompt and the model kept reasoning
  inside it: the frame's `to=self` and an echo of the question came back
  as the answer, and with tools on offer the budget's mask took the tool
  recipient away with the reasoning label, so no call was made. Harmony
  (gpt-oss) keeps its opener; `/health.reasoning.switch` says which of
  `template`, `opener` or none a model has.
- `/health.capabilities.thinking` said `true` for a model whose
  vocabulary reserves a think marker pair that its template never writes
  (Granite 4.0 inherits `<think>` from Granite 3.3 and never thinks): a
  thinking budget was set up, reasoning counted, nothing came. Thinking
  is a capability only when the template takes the switch, the family
  opens the reasoning in its frame, or the template opens the marker
  itself; the markers stay reported under `/health.reasoning`.
- A hybrid model prefilled the whole conversation again on every second
  turn when the template renders the finished answer differently from
  the prompt that asked for it (Qwen3 with thinking off: the empty think
  block is in the generation prompt, not in the history). The entry's
  checkpoint sat at the prompt end, behind the point the next round
  agrees with; the last user turn is a boundary now, so the recurrent
  layers resume from where the generation prompt begins. One checkpoint
  more per request for recurrent and sliding-window models, none for
  plain attention.
- The CORS preflight answered `Access-Control-Allow-Headers` with the
  request's `Access-Control-Request-Headers` as sent, and `http.server`
  writes header values unchecked, so a folded request line could write
  into the response's headers. Only header names go back out now.

## [0.1.0a8] - 2026-09-26

### Fixed
- Qwen3, Qwen3-MoE and Qwen3-Next checkpoints with an MRoPE layout
  (`mrope_section` in `rope_scaling`: the Qwen3-VL, Qwen3.5 and Qwen3.8
  text models) failed to load with "Missing 16 parameters:
  ... self_attn.mrope_selector": the layout selector was stored as a
  module array and so counted as a weight. It is no parameter any more;
  the checkpoints load as before.
- The prefix store keyed a prompt on its token ids alone, so the same ids
  handed to the engine with other MRoPE positions (the library API takes
  them) hit an entry whose keys were rotated by the first positions, and
  the answer went wrong from there. Every token rotated at other than
  its index - an image's grid, the text after it, a generated answer
  that the next turn's prompt repeats - is now keyed on its positions by
  one rule, at storing and at lookup alike; a prefix rotated as text
  stays shared with text prompts. Over HTTP the positions follow from
  the tokens and the images, which the key already carries, so no
  request there was affected.

## [0.1.0a7] - 2026-09-26

### Added
- Access control that follows the bind: on loopback nothing is asked; on
  any other `--host` the server starts only with `--api-key <key>`
  (`Authorization: Bearer` or `x-api-key`, `/health` and `/metrics`
  included, 401 otherwise) or `--skip-api-key`, and warns at start that it
  is reachable. The `Host` header must be `localhost`, the bind address or
  one of `--allowed-hosts`, else 403 - a browser's DNS rebinding sends
  another. `/health.api.auth` reports the mode and the hosts.
- `SECURITY.md`: vulnerabilities through GitHub's private reporting.

### Changed
- CORS admits no origin by default; `--allowed-origins` names the pages
  that may call the server (was `*`, any page in a browser could read the
  answers of a server on loopback).
- Python 3.12 or newer (was 3.11; CI has run on 3.12 and 3.14 since the
  first release). `transformers` is capped below 6 in both packages and
  `torch` below 3 in the vision package: a new major of either changes
  the processors and tokenizers the engine is built on, and a cap makes
  that a pull request instead of a surprise. Dependabot watches the
  Actions and both packages weekly and opens a pull request when a
  release falls outside a range.
- The mlx-vlm parts are pinned to the commit tagged `v0.7.1` instead of
  the wheel, so the vendor clock can measure how far upstream moved on
  those files. `tools/vendor_diff.py --clock` reports the age of each git
  pin and the upstream commits since it that touched the vendored files;
  with `--max-days`/`--max-commits` it exits 2 past the limits, and a
  weekly workflow turns that into one issue.
- `developer` reaches a template that knows the role (gpt-oss) as sent;
  one that would only write the word into its frame still gets `system`
  - measured once at load, `/health.template.roles.developer`. Before,
  the role was always rewritten to `system`.

### Fixed
- Qwen3-VL, Qwen3.5 and Qwen3.8 rotated image tokens with one position per
  token; these text models rotate with three (time, height, width - MRoPE,
  `mrope_section` in their configs) and continue the text after an image
  from the block's largest position, fewer than its token count. The
  vision frontend now builds the prompt's positions as the reference's
  `get_rope_index` does, the engine carries them through prefill chunks,
  the prefix store, decoding and the speculative verify, and the vendored
  text models apply them; text prompts take the fast path as before.
  `/health.vision.positions` says `mrope`. Verified against transformers'
  rotary embedding on image positions.
- Muse: the reasoning went into the answer, with `to=self` leaking in
  front of it. The detokenizer drops the space a sequence starts with, so
  the frame's opener ` to=` arrived as `to=`; and the vocabulary merges
  `=self` into one token, so the budget's token form of the opener never
  matched. The frame now takes the opener without its space, and the
  opener's token form is read from the encoding of opener plus label.
- A tool call whose `arguments` are a JSON string (the wire format's own
  shape, which Granite writes inside its block) was refused as "not an
  object"; it is decoded first, reported as `arguments decoded`.
- Harmony and Muse with thinking off and tools declared: the answer's
  opener was forced into the prompt, which skips the channel or recipient
  a tool call needs, so the model could only answer in text. With tools on
  offer the opener stays out and the reasoning budget is set to zero
  instead, which masks the reasoning label alone: the model may call a
  tool, not think.
- A message role outside the format (`system`, `developer`, `user`,
  `assistant`, `tool`) was handed to the template, which rendered it as
  a foreign frame or failed; it is refused with 400 naming the roles.
- A connection that failed while the body was read (an aborted socket)
  raised out of the handler thread after a 500 was written into the
  fault; it is closed quietly.
- `HEAD`, `PUT`, `DELETE` and `PATCH` answered 405 with the error type
  `not_found_error`; now `invalid_request_error` with the code
  `method_not_allowed`. Responses: `background: true` (a stored response
  polled later) is refused as unsupported instead of ignored.
- The engine's table of live requests was read under its lock by the
  handler threads and written without it by the worker; every change now
  happens under the lock.
- A reasoning budget of two or three on a labelled family (Harmony) let
  the block open and counted four: the gate that keeps a block from
  opening reckoned the opener as one token, but the header is three
  (opener, label, label end). The gate counts the whole entry.
- A stop word inside a tool call dropped the call's text between the last
  segment and the word; it stays in the cut-off block, which goes back as
  text or is parsed as the client's parser allows.
- `ResultStream.next_event()` waited on an ended stream instead of
  returning `None` again; the ended flag answers first.
- `top_p` could remove every candidate - in bfloat16 from `top_p 0.001`
  on, in float32 from `1e-8` - and the draw fell on token 0. The vendored
  filter sums in float32 and always keeps the most likely token.
- Text held back inside a think block because it could have begun the
  end marker (`<`, `</`, `</thi`) was released with the real marker and
  read as the answer's; and text on either side of a marker within one
  decoded segment all went to the state after it. The text automaton now
  reports what it released by the state it was released in, and the
  assembler routes each part to its own side - reasoning, answer or tool
  call, a call the block ended in included - and the stream sends what the
  opener released like the whole answer keeps it.
- `/v1/completions` cut the structural markers of a message frame
  (`<|start|>assistant`) out of the raw text; the raw endpoint puts every
  marker back where it was, what the end of the stream flushed included.
- A reasoning budget of zero (or one used up) masked Harmony's shared
  `<|channel|>` marker, which the answer's and a tool's channel need as
  much as the reasoning; the mask now cuts the reasoning label after the
  marker, so `final` and `commentary` stay open.
- `mlx-beam-vision` claimed vision for a checkpoint without
  `preprocessor_config.json` (AutoProcessor hands a bare tokenizer back)
  and every image request failed with a KeyError; such a checkpoint is
  refused at load with the reason.
- A dense Granite checkpoint quantized under the HF names (mlx-vlm's
  conversions, the Granite Vision 8-bit packs) failed to load: only the
  weights of `shared_mlp` and `lm_head` were renamed or dropped, their
  scales and biases stayed behind as "parameters not in model". The two
  projections are renamed independently, so a checkpoint that quantizes
  one of them loads too.
- An emptied generation batch kept the current tokens of its last step,
  and every batch extended onto it concatenated its own: cleared when the
  batch empties.
- Images inside tool results reach the vision frontend: parts in a
  Responses `function_call_output.output` were serialized to JSON text,
  image blocks in a Messages `tool_result.content` were refused with 400.
- An image span ending at the last prompt token is refused before
  admission: that token is fed by the first generation step, which knows
  no image features, so the image would have been read as its
  placeholder's embedding.
- Harmony's reasoning label with stray whitespace (` analysis`,
  `analysis `) was shown as reasoning but not counted against the
  reasoning budget - the budget matched one token form, the routing the
  text. The budget asks the routing's verdict for the label the model
  wrote, the mask that keeps a block from forming cuts the label in both
  forms the vocabulary has, and a header longer than the canonical one
  has its close forced in the step the label ends - judged against what
  the budget has left - so the budget holds to the token.
- `logprobs.content` listed the tokens a think block's end marker
  released (a held space, the start of a marker that was not one) and
  the marker itself as the answer's; the booking now follows the text's
  routing, so the entries describe the content's tokens and nothing else
  - and with `--reasoning-field none`, or on `/v1/completions`, the
  block's markers and label the client sees are among them, a marker
  that ends a message (Harmony's `<|end|>` after the answer) or a
  channel's header (`<|message|>`) is not.
- `temperature nan` and `repetition_penalty 0` were accepted as server
  defaults (flag or `generation_config.json`) and every request that left
  the field failed with 400; a default is checked as a request is.

## [0.1.0a6] - 2026-09-25

### Fixed
- `mlx-beam-vision` installs torch and torchvision. The processors
  transformers ships for its families need them, so a clean install
  refused every vision checkpoint with "requires the Torchvision library"
  and served no image.

## [0.1.0a5] - 2026-09-25

### Added
- One tiny model per architecture class in the test suite - attention
  sinks (gpt-oss), sliding window with NoPE full layers (Muse), MLA
  (GLM-4.7), Mamba-2 + attention (Granite 4), plain attention behind a
  vision wrapper (Mistral 3) - each pushed through batched decode, the KV
  policy, the prefix store across a boundary and the speculative verify
  (`tests/test_model_classes.py`).
- The KV policy checks what a layer can carry before the engine starts:
  attention sinks have no quantized SDPA, an MLA attention reads its
  latent projection back from the cache as an array. Bits on such a layer
  are refused at start with the reason, instead of a worker that dies at
  the first decode step; `/health.kv` lists `quantizable_layers` and the
  `exceptions` with their reason (sliding-window and recurrent layers among
  them).
- Sliding-window layers under the prefix store and the speculative verify.
  A rotated ring cannot trim (its stale tail would stay), so a boundary
  checkpoint now holds the window's state next to the recurrent state and
  a request that shares a system prompt longer than the window restores
  it from there; the verify restores the state before a cycle and writes
  the accepted tokens again. Before, a store entry longer than the window
  was usable only as an exact match, and a full window ended the
  speculative path with an error that took the engine down.
- `--exact-verify`: `positions` runs the verify one token per forward and
  stops at the first rejected draft - exact by construction at plain
  decoding's cost, the reference; `kernels` runs the block forward through
  projections and attention that keep single-row arithmetic (kernels
  vendored from mlx-vlm, MIT) and keeps them only when the warm-up finds
  them bit-equal to single forwards on this machine, else falls back to
  the block verify and says so. In every mode `/health.speculative.exact`
  reports the warm-up width check: does the block forward give the same
  logits as single forwards here (`block_equals_positions`,
  `max_abs_logit_diff`, `argmax_equal`), for every width a cycle can run.
  `positions` checks the row's stop and length limits on each token
  before it feeds the next, so nothing past the cut enters the caches,
  and hands the penalties the tokens fed earlier in the cycle, as a plain
  step would. On Metal (mlx 0.32.2) the kernel path does not pass its own
  check yet and the fallback is what runs; `positions` is the mode that
  is exact there.
- The speculative verify on Mamba-2 hybrids (Granite 4): the layer stashes
  what a partial rollback needs, the rollback replays the selective scan
  over the accepted prefix, bit for bit against a forward of those tokens.
- Two marker families: Harmony (gpt-oss) and Muse (ATEM). The reasoning,
  the answer and a tool call sit behind a label - the channel, or the
  recipient after `<|start|>assistant` - and the text assembler routes by
  what the label says: `analysis` / `self` to the reasoning field, `final`
  / `user` to the content, a recipient naming a tool to a tool call. Tool
  parsers for both (`harmony`: the JSON body of a commentary message;
  `atem`: the `<atem:invoke>` block, values typed by the tool's schema).
  A thinking budget counts from the label the family names as reasoning
  (the answer's channel opens no block) and closes the block the way
  these families do - by opening the answer - forcing the whole sequence; `enable_thinking:
  false` opens the answer in the prompt, since their templates have no
  switch. A recipient marker (` to=`) is read only where the family puts
  one - right after `<|start|>assistant` - so the same characters inside
  an answer stay text. `/health.reasoning` names the family and its
  markers, `/health.tools` the parser.
- The reasoning effort follows what the loaded template does with it,
  measured at load: the kwarg it reads (`reasoning_effort`,
  `reasoning_strength`, ...), whether it checks the word, and the set it
  accepts, reported under `/health.reasoning.effort` and in each model's
  `capabilities.effort` in `/v1/models`. A template that checks gets the
  client's word when it is in the set, else the nearest rung it accepts;
  one that takes the word unchecked gets it as sent (the vocabulary such
  models were trained on); one without the kwarg gets nothing, and one
  whose kwarg takes a number (a token budget) gets no word either
  (`capabilities.effort.takes: tokens`). Before, every word was mapped
  onto one template's three names.
- Anthropic's Messages API: `/v1/messages` (system field, content blocks
  with text, image - a base64 source, served like a chat image part -,
  thinking, tool_use and tool_result, tools with `input_schema`,
  `tool_choice` auto or none, `stop_sequences`, `thinking.budget_tokens`,
  `top_k`) answering in content blocks in the
  order thinking, text, tool_use with Anthropic's stop reasons, usage
  (`cache_read_input_tokens` from the prefix cache) and stream events
  (`message_start`, per block start / delta / stop, `message_delta`,
  `message_stop`, `ping`), errors in Anthropic's envelope; and
  `/v1/messages/count_tokens`. Tool arguments go out in one
  `input_json_delta` when the call closes. A `cache_control` marker on
  any block is accepted and does nothing: the prefix store caches every
  turn by itself, and a client that marks blocks is not refused for it.
  `input_tokens` in the usage counts what was prefilled, the cached part
  excluded, so the two add up to the prompt. A `stop_sequence` stop
  reason names the sequence that ended the text.
- A repair ladder for tool calls: the parser's own reading, validated
  against the tool's declared schema; when the parser refuses, a reading
  of the text with the usual defects of model JSON mended (a code fence,
  Python's literals, single-quoted strings read with their escapes so an
  apostrophe inside stays one, a trailing comma, braces left open - in
  the syntax only, a string's content is never touched); when the
  schema objects, values coerced where they plainly are the
  declared type written another way ("42" for an integer, "true" for a
  boolean, a JSON text for an object). Every rung is validated again,
  nothing is invented, what a rung did is the call's `repair_actions`,
  and a call no rung makes valid still comes back as text. The mending
  applies to parsers that read JSON and to blocks the model closed: a
  block cut off by `max_tokens` is not completed into a call the model
  never made. A call to a tool the request did not declare is text, not
  a call. `/health.tools.repairs` counts the rungs.
- `/metrics` in Prometheus' text format from the same counters `/health`
  reports (`mlx_beam_*`: requests, tokens, seconds, memory, the prefix
  store, tool-call rungs, the speculator), plus the four `vllm:` names
  dashboards read most; each metric's `# HELP` and `# TYPE` once, as the
  exposition format requires.
- `/v1/models` entries carry `context_length` and `max_model_len` (the
  context the engine serves), `max_completion_tokens` (the default a
  request may override), `input_modalities`, `owned_by: mlx-beam` and the
  `capabilities` object with the effort measurement; chat and text
  completions carry a `system_fingerprint` (model, version and KV layout
  hashed).
- A prefill valve. The next prefill call's peak is estimated from the
  bytes per token the calls before cost on this machine (learned from the
  allocator's peak) and held under the smaller of the device's
  recommended working set and what the process holds plus what the
  system has free - dynamic, for a memory other engines share. A call
  that would not fit is cut to the width that does (on a grid of 64
  tokens); below the narrowest width the round prefills nobody and
  decoding goes on, instead of Metal failing with an error nothing can
  catch. A stall that cannot end by itself - nothing decodes, so nothing
  will free memory - first evicts the prefix store one entry at a time,
  then refuses the widest waiting prompt with a 400 (it does not fit
  beside what runs) instead of holding every prompt behind it for ever.
  `/health.prefill_valve` reports the estimate, the ceiling, the calls
  cut, the rounds stalled and the prompts refused. Thresholds and the
  estimate's accuracy are to be measured on the Mac.
- A checkpoint in the package layout is read through its manifest:
  `config.json` names it (`extras.manifest`), `parts.mtp` names the draft
  head's file, bits, group size and norm convention, and the file is
  checked against the manifest's SHA-256 before it is loaded - a head whose
  bytes differ from what the package was measured with is refused. A
  plain checkpoint keeps the old paths (`mtp_file`, `mtp.*` in the shards)
  and the loader's defaults.
- The KV prefill mode a package measured for its own profile
  (`parts.kv_config.prefill.mode` in the manifest) applies when
  `--kv-config` names that file: the same bytes as the manifest's SHA-256
  when it has one, else the same path; the profile's own `prefill` and
  `--kv-prefill` still win. `/health.kv.prefill_source` says `manifest`
  when it came from there.
- The site's pages share one navigation; the current page is marked and
  links that leave the site say so.
- Speculative decoding for sampled requests. The target draws every
  verify position by Gumbel-max under a key per position, the draft head
  drafts under the same keys, and a draft is accepted when it equals the
  target's draw: no residual distribution, no draft probabilities, and
  the committed token has the target's own distribution whatever was
  drafted (chi-square over 2048 seeds against a draft that is always
  wrong; every possible first draft enumerated against the plain
  transcript). A seeded request gives the same tokens with and without
  the draft head. Logit bias, repetition, presence and frequency
  penalties apply per verify position over the context that position
  would have seen; a thinking budget speculates whenever its state cannot
  change within the cycle, the opener mask included - only the forced
  close itself runs in plain steps.
- The draft head keeps its history over the whole conversation. The
  prefill runs the trunk without the `lm_head` over each prompt chunk
  (its logits were discarded before) and feeds the hidden states to the
  head as pairs with the next token; every plain step queues its pair, so
  a row that decoded beside another for a while still drafts with a whole
  history when it is alone again; the history at each message boundary
  and at the end of a row is stored beside the prefix-cache entry, and a
  conversation that continues, or a request that shares the system block,
  resumes it from there. Prompts longer than 8192 tokens are primed from
  their last 8192 positions on, and a stored history longer than that is
  cut to its last 8192 pairs on restore with their rotary positions
  rewound, as a head that started at the window would hold them - the
  rotated rows of the head's own layout (MLA keeps them in the values),
  moved by the module's rotation alone (a YaRN amplitude is not applied
  twice); a head whose rotation cannot be rewound keeps its history whole. `/health.speculative.proposer` counts
  `primed_pairs` and `histories_restored`. Measured before on the 27B
  head: 2.39 against 2.23 tokens per cycle with and without the prompt
  primed.
- A depth regulator. Each cycle's draft depth is chosen below
  `--max-draft-tokens` from what was measured on the machine: the
  acceptance at each chain position and the wall time of a cycle at each
  depth against the wall time of a plain step (measured, not assumed);
  the depth with the best expected tokens per time runs, a neighbour is
  probed now and then. A cycle that commits fewer tokens than its cost in
  plain steps is a loss; sixteen in a row park the proposer for a
  cooldown of plain steps that doubles each time (128 to 4096) until a
  cycle wins again. The plain step is measured again every 64 cycles, in
  the context the row is in by then, and the regulator starts over after
  the warm-up (whose cycles ran cold over a few tokens); a cycle the row
  was not eligible for does not count, the acceptance is learned from the
  drafts actually made. `/health.speculative` reports the current `depth`
  (the cap as `max_depth`) and under `regulator` the acceptance by
  position, the costs, the rates, the tokens saved, `parked` with the
  reason and the cooldown left.
- A second draft-head form: the NextN layer of GLM-4.7 / DeepSeek-V3
  (`enorm`, `hnorm`, `eh_proj`, one full decoder layer with its MoE,
  `shared_head`), read from `mtp/weights.safetensors` or the shards under
  the checkpoint's own names through the trunk's sanitize (experts
  stacked, latent projection split), with its own embedding and output
  head when the checkpoint ships them. The tensors say the form; the
  manifest's `parts.mtp.form` may confirm it, not contradict it.
  `/health.speculative.proposer.form` names it. Exercised against a tiny
  GLM with a random head; acceptance on the real package is still to be
  measured.
- The core's side of images. A request carries image spans - placeholder
  positions with the features a frontend computed, and per-layer extras
  for towers that add them after the first text layers (DeepStack) - and
  the prefill embeds them in place of the placeholders' vocabulary
  embeddings, chunk by chunk, beside text-only rows. The prefix cache
  keys on the image's digest, so the same placeholders with another
  image never meet; a stride checkpoint never lands inside an image.
  Chat and Responses requests take OpenAI's `image_url` / `input_image`
  parts as `data:` URLs (nothing is fetched; a base64 payload may be
  wrapped in lines); an image request goes through the same effort
  ladder and template checks as text, and a processor's refusal is the
  client's 400. The frontend says where the assistant's own turn begins
  in the prompt, so a think marker inside a user message beside an image
  is text, not an open block. What serves the images is a separate package found
  through the entry-point group `mlx_beam.modalities`; without one the
  core answers image input with a 400 that says what is missing and
  points at `/health.vision`. A frontend states what it needs of the
  text model (input embeddings; the layer hook for per-layer extras) -
  before its tower is read, when the provider can tell from the config -
  and a frontend the model cannot serve is refused with the reason in
  `/health.vision`; an image request the model cannot serve is a 400,
  never a dead worker. `--chat-template` and `--trust-remote-code` reach
  the frontend's processor. `/health.vision` and `capabilities.vision`
  say what was found.
- `mlx-beam-vision`, the first package beside the core
  (`packages/mlx-beam-vision`, its own project on PyPI, installed by
  `mlx-beam[vision]`): five tower families vendored from mlx-vlm (MIT) -
  Qwen3-VL (which Qwen3.5 and Qwen3.8 carry unchanged, DeepStack
  included), Pixtral for Mistral 3 (an image's rows as separate spans;
  the HF layout and mlx-vlm's conversions both load), Gemma 4 E-series
  (image; the processor's patchified inputs with their patch positions),
  Muse Glimmer, Granite Vision 4.1 (AnyRes tiles, window Q-Former
  projectors adding features ahead of their text layers, the tiles a
  processor pads onto an image left out, the unpadding rounded as the
  reference does; its checkpoints load as text through a
  `granite4_vision` model class, the dense or the Mamba-2 hybrid text
  model by the config) - each with its projector after the reference
  implementation; the checkpoint's own processor through transformers
  (5.15 or later) renders the template and expands the placeholders, its
  BOS not added twice; the tower's tensors come from the checkpoint's
  index (a package's own vision file included) and `/health.vision`
  names the shards; encoder outputs are cached by image digest, bounded
  in bytes, only the images the cache lacks go through the tower; an
  image above 32 megapixels is refused before it is decoded, EXIF
  orientation is applied. Gemma 4 12B (`gemma4_unified`, encoder-free,
  its image tokens attending bidirectionally in the text model) is
  refused with that reason. The workspace builds and tests both
  packages, the release ships both wheels at the same version, and
  import-linter keeps the core from importing the package. Exercised on
  tiny towers against a direct forward; the processors and the real
  towers are a Mac round. Not yet: audio, video, quantized towers.

### Changed
- A seeded request draws by Gumbel-max under a key derived from the seed
  and the position of the token, no longer from a key chain advanced per
  step. Same seed, prompt and settings still give the same tokens; the
  tokens themselves differ from earlier versions for the same seed.
- Dead weight out: an unused recurrent snapshot helper, a duplicate of the
  cache-array walk, store statistics fields nothing set, a speculator flag
  nothing read, a test-only wrapper around the boundary finder; the think
  markers of a request are read once instead of up to three times. A fixed
  request series against the tiny model gives the same bytes before and
  after (golden transcript), the suite is unchanged.
- The `forced` flag of a token now covers the whole forced close, the part
  after the end marker included (a line break, or the answer's opener).
- A request's `reasoning_effort` word lifts a server-side
  `enable_thinking: false` when the request says nothing about thinking
  itself (the client asked for effort, so it wants the reasoning);
  `reasoning_effort: null` in a request clears the server's default word.
  Where a request and a server default disagree, the request wins.
- `--prompt-cache-bytes` is the store's own limit: the caches of running
  requests no longer count against it, so a parallel request cannot push a
  stored conversation out. The budget bounds what the store holds, nothing
  else.
- The README and the site describe what is built in the present tense and
  name what is planned as planned: structured output and GGUF come as
  extras with a guard, audio joins the vision package - and the
  `extra_not_installed` message says so instead of suggesting an install
  line that would do nothing.
- Versions between tags count towards the release they are heading for
  (`0.1.0a5.devN` after `v0.1.0a4`) instead of the next minor; the rolling
  `dev` GitHub release follows every merge to `main`, titled with version
  and date; a tag is refused without its changelog section.
- `--max-context` help text: only a prompt whose reserve does not fit is a
  400, a larger `max_tokens` is served capped.
- The test suite asserts bit-equality with plain decoding only where the
  machine's own width probe finds the block forward bit-equal to single
  steps (the CPU); on Metal the block verify's tokens are the kernels' and
  the tests check the run, not the transcript. The per-position mode stays
  exact everywhere.

### Fixed
- A proposer or sampler that fails at admission fails that request, not
  the worker.
- The reasoning budget sees every token before the next decode step. While
  a prefill shared the worker the generator ran several steps per call and
  the budget observed them afterwards, so a forced close armed late and the
  block overran its cap (up to a prefill slice's worth of tokens); the
  engine now observes each step from inside the generator (`on_step`).
- A response that is not streamed notices a client that went away: the
  socket is peeked once a second and the row cancelled, instead of
  decoding to `max_tokens` for nobody.
- `logprobs.content` books a token whose text the automaton held back (the
  start of a possible stop word or marker) with the token that releases
  it; the eos token is never an entry, whatever its arrival flushed. Byte
  tokens carry their own bytes, not those of U+FFFD - a SentencePiece
  byte token (`<0xE2>`) its hex, a BPE one its byte alphabet.
- `/v1/completions` no longer repeats a think opener the raw prompt ends
  with; the reasoning state is seeded from the assistant's own frame only,
  so a `<think>` or a recipient label inside a user message is text.
- The warm-up runs a short prompt through the prefill (three tokens plus
  a decode step), so a KV policy or a prefill path the model cannot carry
  fails at start, as promised, not on the first request.
- A prefix-store entry that cannot be written costs the entry, not the
  engine: the answer is delivered, `/health.prompt_cache.store_failures`
  counts it.
- The speculative batch decodes every row through the trunk's halves; a
  family that scales or softcaps its logits after the projection (Granite,
  Gemma, Muse) now gets that post-processing there too, and the warm-up
  checks the composition against the model's own forward bit for bit.
- A Hugging Face repo id downloads a package's draft head sidecar
  (`mtp/`): a second pass fetches every file the checkpoint's config,
  manifest and weight index name beyond the default patterns.
- `beam serve` checks its flags before the load: the KV policy, the
  template file (a path that names no file is refused instead of rendering
  the path as the template), `--draft-model`, the request defaults and the
  port; every refusal to start is exit code 3, argparse's own stay 2.
  Count flags refuse 0 and negative values. `--trust-remote-code` reaches
  the tokenizer. `--kv-bits` and `--kv-group-size` beat the checkpoint's
  kv_config, as the help text said; the group size's default moved into
  the resolution so a file's value applies only when the flag is unset.
- Chat: `developer` is `system`; `tool_calls` must be a list (400, not
  500); `max_completion_tokens: null` does not hide `max_tokens`;
  `repetition_penalty` must be positive; `tools: []` is no tools.
- A stop sequence of more than one token no longer leaves its start in
  the answer: the sequence's last token goes through the detokenizer so
  the text-level match completes and cuts there (only an eos token is
  dropped unseen). A prefix before an eos, or cut by the length limit, is
  still text.
- `logprobs.content` keeps every token of a multi-byte character: byte
  tokens the detokenizer holds until the character completes are booked
  with the token that completes it, instead of being dropped as
  non-content.

## [0.1.0a4] - 2026-09-25

### Added
- Speculative decoding, first stage: `--draft-model bundled` loads the
  draft head a checkpoint ships (the `mtp_file` its config names, or the
  `mtp.*` tensors in its shards) and verifies its drafts in one forward
  per cycle. Greedy requests decoding alone get up to three drafts per
  cycle, four tokens with the one the model samples after them
  (`--max-draft-tokens` caps the drafts); everything else - several rows
  at once, sampling, a request with repetition penalties, a thinking
  budget about to act - decodes plainly through the same path; a logit
  bias is applied to every verified position, so a request with one still
  speculates. Every committed token is the model's own argmax over the
  verify forward; a rejected draft is taken back from the attention caches
  by a trim and from the recurrent layers by redoing their recurrence over
  the accepted prefix. Against plain decoding that is the same output up
  to the rounding of kernels running at another width (bit-identical in
  bf16 in every measured case, 2026-09-24; in float32 a logit tie can fall
  the other way). Without the flag nothing changes; a checkpoint that
  bundles a head says so at start.
  `/health.speculative` reports the proposer, the depth, cycles, drafted
  and accepted tokens and the plain steps taken instead. Measured on a
  27B hybrid with 8-bit KV, one request: 2.1x tokens per second at depth 3
  (2026-09-19, M4 Pro).
- The head's RMSNorm weights are all shifted by +1 at load, the (1 + w)
  convention of the checkpoint against mlx's w; a per-tensor guess by the
  mean leaves three of the seven unshifted and costs ~14 points of draft
  acceptance.
- A configuration page on the site: the `beam serve` flags as tables
  generated from the parser (CI fails when the page is stale), the request
  fields with their ranges, what a checkpoint may bring along, and the
  order in which flag, checkpoint and request win. `--host`, `--port` and
  `--log-level` gained the help text they lacked.

### Changed
- The tiled quantized attention runs from 64 query tokens on rather than
  from two: a speculative verify of four tokens paid +40 ms per step at
  32k context on the tiles (2026-09-19, M4 Pro, Qwen3.8-27B, 8-bit KV).

## [0.1.0a3] - 2026-09-19

### Added
- `/health` reports `memory: {active, peak, cache}` in bytes from the Metal
  allocator (`mx.get_active_memory`, `get_peak_memory`, `get_cache_memory`).
  Process RSS does not include these buffers, so the full-precision transient
  of an exact prefill was invisible to anything watching `ps`. `POST
  /health/reset-peak` starts a fresh peak window and returns the counters as
  they were, so a test can read one phase's peak rather than the process's;
  mlx zeroes the peak on reset, so it is 0 until the next allocation.
- `--kv-prefill exact|quantized` (default `exact`): a quantized layer is
  kept at model precision while the prompt is prefilled and quantized once
  at the move to decoding, so the prefill never reads quantized data. This
  is what mlx-lm's `generate_step` computes with `quantized_kv_start` at
  the prompt's end (its default of 5000 leaves shorter prompts unquantized
  altogether; a start of 0 quantizes after each prefill chunk). `quantized`
  writes the cache quantized from the first token, the batch path's former
  only behaviour: it saves the prompt's full-precision transient and on
  some models costs accuracy (Gemma 4 at 8 bit: KL 0.022 against 0.0005).
  A `kv_config` object may carry `"prefill": "quantized"` for a profile
  measured with it; the flag beats the profile; `/health` shows the value
  and where it came from. A prefix restored from the prompt store keeps its
  quantized codes across the round trip.

### Fixed
- Gemma 4's think channel is recognised whatever token its label comes
  as. After a tool response the model opens the channel itself and writes
  the label as ` thought` rather than the template's `thought`; the fixed
  two-token opener never matched and `<|channel> thought\n<channel|>`
  leaked into the content. The opener is now the channel marker alone and
  the label up to the line end is part of it, as the template's own
  `strip_thinking` treats it. The reasoning budget counts that marker
  like any single-token opener, so `reasoning_tokens` on Gemma 4 is one
  higher per block than before.

## [0.1.0a2] - 2026-09-18

### Added
- `--kv-config` also takes the list a quantized package ships
  (`[{"layer_idx": 3, "bits": 4, "group_size": 64}, ...]`): the listed
  layers override `--kv-bits`, the rest follow it.

### Fixed
- The same prompt sent again resumes from the stored entry instead of
  prefilling from scratch on hybrid models: the prompt's checkpoint is taken
  before its last token, which is the token a lookup keeps to prefill.
- A conversation is one store entry, not one per turn: when a finished
  turn extends a stored entry, it inherits that entry's checkpoints and
  its recurrent end state, then replaces it. What is freed is the old
  entry's KV cache and its place in the entry count; every position the
  old entry could restore, the new one can. A request restored on an
  entry's end carries that state along, so it keeps its restore point
  even if the entry is replaced or evicted before the request finishes.
- `max_context` (and the vocabulary size) are read through multimodal
  wrapper configs (`text_config`, the nested language model), so a
  Qwen3.5-class model reports its window instead of `null`.

## [0.1.0a1] - 2026-09-18

The first release.

### Added
- Engine: one worker thread, continuous batching, a KV policy per layer;
  `/health` reports the cache layout that was actually built.
  `--decode-concurrency` / `--prompt-concurrency` set the batch sizes.
- OpenAI-compatible server: `/v1/chat/completions`, `/v1/completions`,
  `/v1/responses` (stateless, function tools), `/v1/models`; `beam serve`.
- Reasoning: the model's thinking goes to the `reasoning` field;
  `--reasoning-field` switches to `reasoning_content`, both, or none
  (markers stay in the text). `/v1/completions` returns the raw text,
  markers included.
- Reasoning budget: `--max-reasoning-tokens` and `--min-response-tokens`
  (per request `max_reasoning_tokens` / `min_response_tokens`); at the
  budget the think block is closed by force and the answer keeps its
  reserve; `usage.completion_tokens_details` reports `thinking_truncated`
  / `response_truncated`.
- Tool calls: parsers for the Qwen, Mistral and JSON dialects; a call the
  parser cannot read comes back as text, markers and all, with the real
  `finish_reason`. Arguments reach the chat template as a mapping.
- Prefix store with recurrent-state checkpoints: hybrid models resume from
  the last system or user boundary instead of re-prefilling everything;
  the system block is its own entry, a checkpoint every 2048 prefill
  tokens.
- Quantized KV cache for the batch path and a tiled quantized attention,
  ported from mlx-optiq (see `VENDORED.md`).
- Scheduler: prefill and decode share the worker without padding or
  stalls; a long prefill cannot be starved by short prompts
  (`/health` counts `prefill_starved_calls`).
- Sampling: `seed` per request, `xtc_probability`, `xtc_threshold`,
  `min_tokens_to_keep`, `presence_context_size`, `frequency_context_size`;
  `logprobs` / `top_logprobs` on chat, the legacy integer `logprobs` on
  completions.
- Request defaults with provenance: `--max-completion-tokens`, `--temp`,
  `--top-p`, `--top-k`, `--min-p` beat the model's `generation_config.json`,
  which beats mlx-lm's defaults; `/health` and the start banner say which.
- Request aliases: `max_tokens`, `thinking_token_budget`,
  `reasoning: {effort, max_tokens}`, top-level `enable_thinking`;
  `reasoning_effort` is mapped onto the levels the template accepts.
- Flags: `--chat-template` (text or `.jinja` path),
  `--use-default-chat-template`, `--chat-template-args`,
  `--allowed-origins`, `--max-prompt-tokens`, `--max-queued` (a 503 with
  `Retry-After` beyond it), `--model-alias`, `--prompt-cache-bytes`,
  `--max-context`; flags are checked before the model loads.
- Server: 30 s socket timeout with the request cancelled on a stalled
  client, SSE keep-alive comments while the worker makes progress, CORS
  preflight, JSON errors with the right status for malformed requests.
- Vendored mlx-lm (inference subset, pinned commit) with four local
  changes: package-relative imports, prefill mask for hybrids, per-step
  cache eval, and a scheduler that neither pads nor stalls (see
  `VENDORED.md`).
- Project skeleton: `beam --version`, `beam doctor`, packaging with
  hatch-vcs, pre-commit (black, isort, ruff), CI on Apple silicon,
  contribution rules.
