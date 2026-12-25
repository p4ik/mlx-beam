---
layout: ../layouts/Doc.astro
title: Configuration
description: Where a running server takes its values from, and which one wins.
---

A value comes from one of three places: a flag at start, a field in the request, or the checkpoint itself; MLX's own limits of a GPU command buffer (`MLX_MAX_OPS_PER_BUFFER`, `MLX_MAX_MB_PER_BUFFER`) come from the environment, else, while the KV cache is small, from the package manifest or the model family. **A flag beats the checkpoint, a request beats both.** Hard caps only go down: a request may lower `--max-prompt-tokens`, never raise it, and `--max-context` never exceeds the model's own window. `/health` names every default with its source.

## Start: `beam serve` flags

Flags take mlx-lm's names where mlx-lm has one. `beam serve --help` prints the same list; the tables are generated from the parser and checked in CI. Hover a shortened description for the whole text.

<!-- generated: beam serve flags -->

### Server

| Flag | Value | Default | What it does |
|---|---|---|---|
| `--model` | text | — | <span class="hint" tabindex="0" data-tip="local path or Hugging Face repo id; from a repo id, an image part in a file of its own is fetched only when an installed package serves it">local path or Hugging Face repo id</span> |
| `--model-alias` | text | — | <span class="hint" tabindex="0" data-tip="model id shown to clients (default: --model)">model id shown to clients</span> |
| `--reasoning-field` | `reasoning` / `reasoning_content` / `both` / `none` | `reasoning` | <span class="hint" tabindex="0" data-tip="where a chat completion carries the model&#x27;s thinking: the field name(s), or none to leave it in the content, with the markers that the model writes around it and around its notes to the user">where a chat completion carries the model's thinking</span> |
| `--host` | text | `127.0.0.1` | <span class="hint" tabindex="0" data-tip="address to listen on, IPv4 or IPv6; a name with both listens on IPv4">address to listen on, IPv4 or IPv6</span> |
| `--port` | integer 1-65535 | `8000` | TCP port to listen on |
| `--allowed-origins` | `ORIGIN` (one or more) | — | <span class="hint" tabindex="0" data-tip="pages a browser may call the server from and read the answers of; any other page&#x27;s Origin gets 403, requests without an Origin header (CLI, SDKs, curl) are not affected; each one as a browser sends it, https://app.example without a slash at the end, or * for every page; null and an entry that no browser sends stop the start; by default none">pages a browser may call the server from and read the answers of</span> |
| `--max-queued` | integer ≥ 1 | — | <span class="hint" tabindex="0" data-tip="requests allowed to wait for a batch slot; one more is a 503 with Retry-After (default: unlimited). /health.queued can be higher: it also counts prompts that wait although a slot is free">requests allowed to wait for a batch slot</span> |
| `--trust-remote-code` | switch | — | <span class="hint" tabindex="0" data-tip="run code shipped inside the checkpoint: its model_file, tokenizer or processor">run code shipped inside the checkpoint</span> |
| `--log-level` | `DEBUG` / `INFO` / `WARNING` / `ERROR` | `INFO` | how much the server log says |

### Access

| Flag | Value | Default | What it does |
|---|---|---|---|
| `--api-key` | `KEY` | — | <span class="hint" tabindex="0" data-tip="the key every request must carry (Authorization: Bearer or x-api-key); required off loopback unless --skip-api-key">the key every request must carry</span> |
| `--skip-api-key` | switch | — | serve without a key on a non-loopback --host, on purpose |
| `--allowed-hosts` | `HOST` (one or more) | — | <span class="hint" tabindex="0" data-tip="Host header values accepted next to localhost and --host, e.g. the machine&#x27;s name or LAN address behind a wildcard bind; other hosts get 403">Host header values accepted next to localhost and --host, e.g. the machine's name or LAN address behind a wildcard bind</span> |

### Chat template

| Flag | Value | Default | What it does |
|---|---|---|---|
| `--chat-template` | text | — | Jinja text, or the path of a .jinja file, used instead of the model's own template |
| `--use-default-chat-template` | switch | — | give a model that ships no chat template a plain ChatML one |
| `--chat-template-args` | `JSON` | — | <span class="hint" tabindex="0" data-tip="handed to every template render, e.g. &#x27;{&quot;enable_thinking&quot;: false}&#x27;; a request&#x27;s own fields and chat_template_kwargs override it. enable_thinking and reasoning_effort are read as the request fields of those names, and thinking_budget as max_reasoning_tokens where the template does not read it; without them the model&#x27;s own template decides whether it thinks; a value they do not take and a setting of the renderer, such as chat_template or bos_token, stop the start, and for the Qwen4 MoE format so do a switch and a word that contradict each other">handed to every template render, e.g. '{"enable_thinking": false}'</span> |

### Token limits

Every value counts tokens; each one counts a different set.

| Flag | Value | Default | What it does |
|---|---|---|---|
| `--max-context` | integer ≥ 1 | — | <span class="hint" tabindex="0" data-tip="prompt plus generated tokens, a hard cap: a prompt whose reserve does not fit is a 400, a larger max_tokens is served capped at what the context holds (default: the model&#x27;s own context length); on gpt-oss and Muse the context must also leave the reserve room for the smallest reasoning block (see --min-response-tokens)">prompt plus generated tokens, a hard cap</span> |
| `--max-prompt-tokens` | integer ≥ 1 | — | <span class="hint" tabindex="0" data-tip="prompt tokens, a hard cap below the context: a longer prompt is a 400; a request&#x27;s max_prompt_tokens may only lower it">prompt tokens, a hard cap below the context</span> |
| `--max-completion-tokens` | integer ≥ 1 | — | <span class="hint" tabindex="0" data-tip="generated tokens when the client sends no max_tokens / max_completion_tokens / max_output_tokens; the request overrides (mlx-lm: --max-tokens, default 512)">generated tokens when the client sends no max_tokens / max_completion_tokens / max_output_tokens</span> |
| `--max-reasoning-tokens` | integer ≥ 0 | — | <span class="hint" tabindex="0" data-tip="reasoning tokens (what usage.reasoning_tokens counts) when the client sends no max_reasoning_tokens; the think block is closed by force at the budget, once a character or a tool call opener the model began is whole (up to 3 tokens over it for a character, the opener&#x27;s length less 2 for an opener) (default: unbounded); 0 switches reasoning off for requests that do not ask for it - a request that switches thinking on (enable_thinking, thinking.type enabled, an effort word but output_config.effort) is bound by its room alone; a model that opens its reasoning as a message of its own and has no switch in its template (gpt-oss, Muse) refuses a budget below its smallest block (a default below it other than 0 already at start)">reasoning tokens</span> |
| `--min-response-tokens` | integer ≥ 0 | `0` | <span class="hint" tabindex="0" data-tip="tokens kept for the answer after the think block when the client sends no min_response_tokens; the reasoning budget is cut to leave them, and a request whose context cannot hold them is a 400 - as is one in which they leave no room for the smallest reasoning block, on a model that opens its reasoning as a message of its own and has no switch in its template (gpt-oss, Muse); limits that refuse every chat request without limits of its own stop the start">tokens kept for the answer after the think block when the client sends no min_response_tokens</span> |

### Sampling defaults

Used when the client sends nothing; a flag beats the model's generation_config.json, which beats mlx-lm's defaults.

| Flag | Value | Default | What it does |
|---|---|---|---|
| `--temp` | number | — | temperature |
| `--top-p` | number | — | nucleus sampling |
| `--top-k` | integer ≥ 0 | — | <span class="hint" tabindex="0" data-tip="top-k sampling (0 = off)">top-k sampling</span> |
| `--min-p` | number | — | <span class="hint" tabindex="0" data-tip="min-p sampling (0 = off)">min-p sampling</span> |

### KV cache

| Flag | Value | Default | What it does |
|---|---|---|---|
| `--kv-bits` | `4` / `8` | — | quantize the full-attention KV cache to this many bits |
| `--kv-group-size` | `32` / `64` / `128` | — | <span class="hint" tabindex="0" data-tip="group size of the KV quantization (default: 64, or what the checkpoint&#x27;s kv_config carries; the flag beats the file)">group size of the KV quantization</span> |
| `--kv-config` | text | — | <span class="hint" tabindex="0" data-tip="JSON file, bits per layer: {&quot;bits&quot;: 4, &quot;group_size&quot;: 64, &quot;layers&quot;: {&quot;3&quot;: 8}}, or the list a quantized package ships ([{&quot;layer_idx&quot;: 3, &quot;bits&quot;: 4, &quot;group_size&quot;: 64}, ...]): listed layers take their bits, unlisted ones follow --kv-bits (optiq leaves them at full precision and ignores --kv-bits)">JSON file, bits per layer</span> |
| `--kv-prefill` | `auto` / `exact` / `quantized` | `auto` | <span class="hint" tabindex="0" data-tip="when a quantized layer becomes quantized: &#x27;auto&#x27; takes the mode that the profile of --kv-config names, else the one the package measured for that profile, else &#x27;exact&#x27;; &#x27;exact&#x27; keeps the prompt at model precision while it is prefilled and quantizes at the handover to decoding (mlx-lm&#x27;s generate_step with quantized_kv_start at the prompt&#x27;s end); &#x27;quantized&#x27; writes it quantized from the first token, which saves the prompt&#x27;s full-precision transient (~2 GB for a 64k prompt on a 27B) and on some models costs accuracy - use it for a profile that was measured with it (a kv_config object may carry &quot;prefill&quot;: &quot;quantized&quot;)">when a quantized layer becomes quantized</span> |

### Batching

| Flag | Value | Default | What it does |
|---|---|---|---|
| `--decode-concurrency` | integer ≥ 1 | — | <span class="hint" tabindex="0" data-tip="sequences in one batch, those still prefilled included (default: 8, or --prompt-concurrency where that is more)">sequences in one batch, those still prefilled included</span> |
| `--prompt-concurrency` | integer ≥ 1 | — | <span class="hint" tabindex="0" data-tip="prompts prefilled in one batch, at most --decode-concurrency (default: 2, or --decode-concurrency where that is less)">prompts prefilled in one batch, at most --decode-concurrency</span> |
| `--prefill-step-size` | integer ≥ 1 | `2048` | prompt tokens per model call while prefilling |
| `--prefill-slice` | integer ≥ 1 | `512` | prompt tokens a prefill runs before decode gets a turn |
| `--decode-share` | `SHARE` | `0.5` | <span class="hint" tabindex="0" data-tip="share of the worker&#x27;s time decode keeps while a prefill runs (0-1)">share of the worker's time decode keeps while a prefill runs</span> |

### Speculative decoding

Off unless asked; a checkpoint that bundles a draft head says so at start.

| Flag | Value | Default | What it does |
|---|---|---|---|
| `--draft-model` | text | — | <span class="hint" tabindex="0" data-tip="the proposer that drafts tokens for the verify pass: &#x27;bundled&#x27; takes the draft head the checkpoint ships (the package manifest&#x27;s parts.mtp, config.json mtp_file, or mtp.* tensors in the shards); a repo or path for an external drafter is not supported yet">the proposer that drafts tokens for the verify pass</span> |
| `--exact-verify` | `auto` / `off` / `kernels` | `auto` | <span class="hint" tabindex="0" data-tip="how the verify runs: &#x27;auto&#x27; picks the block verify for every model, and the log and /health.speculative name the setting and the verify it picked; &#x27;off&#x27; forces the block verify, a cycle&#x27;s drafts in one forward (the fast path); /health.speculative.exact reports the warm-up&#x27;s measurement of it; its block_equals_positions is false where the block forward differs from one-token forwards; &#x27;kernels&#x27; runs that forward through projections and attention that keep single-row arithmetic for a block (vendored from mlx-vlm), in every batch, with no check at start; a model whose attention takes a sparse path these kernels do not reach is refused at start. On Metal the kernels do not always compute bit-equal to one-token forwards. Under each mode a model whose recurrent layers cannot take a verify block back is refused at start">how the verify runs</span> |
| `--max-draft-tokens` | integer ≥ 1 | `3` | <span class="hint" tabindex="0" data-tip="cap on the draft head&#x27;s drafts per cycle and row; the regulator picks each cycle&#x27;s depth up to it from the acceptance and the cycle cost it measures per batch width, a lookup&#x27;s copies run to --max-lookup-tokens (default: 3)">cap on the draft head's drafts per cycle and row</span> |
| `--lookup` | switch | — | <span class="hint" tabindex="0" data-tip="draft from the request&#x27;s own context: when its last --min-lookup-match tokens occurred before, the tokens that followed are proposed, for any model the verify path serves, no draft head needed; beside --draft-model bundled the lookup goes first, and where it finds nothing the head drafts, as deep as pays off">draft from the request's own context</span> |
| `--max-lookup-tokens` | integer ≥ 1 | `16` | <span class="hint" tabindex="0" data-tip="most drafts a lookup hands out per cycle and row, whatever depth the regulator picks for the head, at most 32; a row whose long copies fail is cut to 8 and probes again (default: 16)">most drafts a lookup hands out per cycle and row, whatever depth the regulator picks for the head, at most 32</span> |
| `--min-lookup-match` | integer | `3` | <span class="hint" tabindex="0" data-tip="tokens that must match before the lookup drafts, from 2 to 16 (default: 3)">tokens that must match before the lookup drafts, from 2 to 16</span> |

### Prompt cache

| Flag | Value | Default | What it does |
|---|---|---|---|
| `--prompt-cache-size` | integer ≥ 1 | `16` | <span class="hint" tabindex="0" data-tip="stored prefixes: a number of entries, not a size in bytes">stored prefixes</span> |
| `--prompt-cache-bytes` | integer ≥ 1 | — | <span class="hint" tabindex="0" data-tip="RAM budget in bytes for the stored prefixes (default: unlimited), separate from the caches of running requests; a conversation it has no room for is not stored">RAM budget in bytes for the stored prefixes</span> |
| `--prompt-cache-dir` | `DIR` | — | <span class="hint" tabindex="0" data-tip="directory the store is written to on a clean stop and read back from after start, one folder per model revision and KV layout; anything else in it but Finder&#x27;s .DS_Store file stops the start (default: none; the store lives in RAM only)">directory the store is written to on a clean stop and read back from after start, one folder per model revision and KV layout</span> |
| `--prompt-cache-save-seconds` | `SECONDS` | `8.0` | <span class="hint" tabindex="0" data-tip="time budget for writing the store on a stop; system entries go first, then conversations newest first, the rest is dropped">time budget for writing the store on a stop</span> |
| `--prompt-cache-disk-bytes` | integer ≥ 1 | `107374182400` | <span class="hint" tabindex="0" data-tip="cap on the prompt cache&#x27;s folders in --prompt-cache-dir across model revisions and layouts: at the start and at each save, other folders go while they exceed it, the least recently saved first, never one another process holds">cap on the prompt cache's folders in --prompt-cache-dir across model revisions and layouts</span> |

### Weights on disk

Every weight is held in memory unless a flag here leaves a part in the checkpoint's files.

| Flag | Value | Default | What it does |
|---|---|---|---|
| `--stream-ngram-table` | switch | — | <span class="hint" tabindex="0" data-tip="read the n-gram table of a Qwen4 MoE checkpoint from its files instead of holding it in memory: only the rows of the tokens at hand and of the next part of a prompt are read, and they are dequantized as the resident table does, with the same result bit for bit. A checkpoint without such a table, or with one the reader cannot stream, stops the start; /health.streamed reports the reads">read the n-gram table of a Qwen4 MoE checkpoint from its files instead of holding it in memory</span> |

<!-- /generated -->

`--prompt-cache-dir` keeps the prompt cache across restarts: on a clean stop the engine writes its store there, one folder per model revision and KV layout with a manifest and one file per entry, and reads it back after the start. Each file has all of its entry, also what entries share in RAM, so the folder of a configuration can grow larger than the store in RAM (`--prompt-cache-bytes`). It holds the entries that fit under `--prompt-cache-disk-bytes`, the system prompts first and then the newest conversations, and the log names how many do not. At the start and at each save whole folders of other configurations are removed while the cache's folders exceed `--prompt-cache-disk-bytes`. The directory holds only what the cache writes: anything else in it stops the start, and the removal neither counts nor touches it. Finder's `.DS_Store` file is the one entry that does not stop the start; the removal neither counts nor deletes it, in the directory or in one of the cache's folders. The files hold the conversations in another form: the directory is created with mode 0700 and without the ACL entries it would inherit, also when a save finds it gone, and one whose mode or ACL lets others than its owner in stops the start (on Linux, its default ACL counts, which the files in it would inherit).

`--stream-ngram-table` leaves the n-gram table of a Qwen4 MoE checkpoint in its files (12.8 of the 35.2 GB of its 4-bit conversion): each forward hashes its tokens, reads the rows it needs (one per hash head and position) in one pass, each row once, and dequantizes them as the table in memory would, so the tokens are the same bit for bit. After a start, or once the system has dropped the pages from its cache, the rows come from the SSD. The rows of a prompt are read on a thread of their own, those of the next prefill chunk while the GPU works on the one before it; the rows of two chunks are held, and for a moment those of earlier chunks that the thread copies from: up to two for one prompt, more when prompts join. The prefill valve counts them all, and they go before a prompt is refused for want of memory. A decode step is queued on the GPU before its token is known, as with the table in memory: a kernel in it waits at the n-gram layer until a thread has read the rows, and checks that they are those of its token. When a kernel gets no rows for three seconds, its wait ends with an error. A read that no kernel waits for has no limit. A forward that checks drafts waits in the same way. The rows are read before the forward is queued when it has more than 32 tokens, all requests together, for files on a network volume, and on macOS 14 and older. When nothing came from the disk for 30 seconds, a page that is not in the file cache is read before a step is queued, if a sample of 1,000 pages of the table's files has one: so no kernel waits for a disk that sleeps. Measured on mlx-community/Qwen4-35B-A3B-oQ4e-mtp (2026-12-06, M4 Pro, 64 GB, one request at a time, the table's files read once before the start): 21.0 instead of 33.8 GB active after load. A checkpoint of another family is refused before its weights are fetched. A read error - a short read, an I/O error, a failed `fstat`, or a file whose size or modification time changed since it was indexed - or rows that come too late stop the engine: every running request gets the error, none an answer from other rows. `/health.streamed` reports the layout found, the rows and bytes left on disk, the arrays the streamed embedding holds (the hash's constants alone; the start stops if an array of the table is still reachable from the model), the bytes held for prefill chunks, with all that the reading needs (`ahead_bytes`), and the passes, rows, reads, bytes and read errors so far, with the passes made ahead of the model (`ahead_waves`) and the time prefill chunks waited for theirs (`ahead_wait_us`), and under `late_rows` where decode steps can wait for theirs and why, how many forwards did, how many read them before they were queued (`read_first`), and how often the kernels looked before the rows were there.

`--lookup` drafts copies from the request's own context: its prompt, the part the prompt cache covered included, and every token the row went through since. A row's context is indexed by runs of `--min-lookup-match` tokens at its first draft, not while the request waits for a slot. When the last of those tokens, the newest being the one the model just sampled, occurred before, the three newest earlier occurrences compete: the one whose match reaches furthest back wins, the newer on a tie, and the tokens that followed it are the draft - twice as many as the match is long, up to `--max-lookup-tokens`, and a copy that reaches the end of the context runs on into the tokens it matched. The verify keeps a copy as far as the model writes the same. A gate per row counts the tokens that held: after two long copies in a row that held under half, the row's copies are cut to 8; after eight cycles in a row that held nothing, the row drafts nothing. A cut row probes a long copy again every eight cycles, a row that drafts nothing every eight calls. Beside `--draft-model bundled` the lookup goes first and the draft head drafts where it finds nothing; the regulator picks the head's depth and judges the head's rows on their own, against the head's own price - the median of its last three cycles alone at that depth - and where rows copy beside the head, the lookup sits out a cycle when that price is missing or old, and after every park of the head. A model whose recurrent layers cannot take a verify block back is refused at start, under each `--exact-verify` mode. Under `auto` the server speculates on every other model with the block verify, and the log and `/health.speculative` name the setting and the verify; `kernels` refuses a model whose attention takes a sparse path the exact kernels do not reach, before its weights are fetched.

## Request: fields a call may send

`/v1/chat/completions` takes the fields below. `/v1/completions` takes the sampling, penalty and stop fields plus `prompt`, `echo` and an integer `logprobs`; `/v1/responses` takes them in its own shape; `/v1/messages` takes Anthropic's fields and answers in Anthropic's blocks, events and errors. A field left out falls back to the server's default.

| Field | Values | What it does |
|---|---|---|
| `messages`<br>`input` | roles `system`, `developer`, `user`, `assistant`; `tool` for a result on `/v1/chat/completions`, a `function_call_output` on `/v1/responses`; `user`, `assistant` and `system` on `/v1/messages`, a result in a `tool_result` | <span class="hint" tabindex="0" data-tip="developer becomes system for a template that does not know it. /health.template.roles says how the template of this model takes the roles.">The conversation</span> |
| `messages`: several system messages at the start | roles `system`, `developer` | <span class="hint" tabindex="0" data-tip="Joined into one where the template writes only one, or writes more than the message for each, such as all tools again. /health.template.roles.system_at_start says which.">Each one reaches the model</span> |
| `messages`: a system message inside the conversation | roles `system`, `developer`; on `/v1/messages` `system` alone, behind a user message, with an answer or nothing behind it | <span class="hint" tabindex="0" data-tip="It keeps its place where the template writes it there as the system's and adds nothing else; elsewhere it stands, marked as a system reminder, in the user message or the tool result beside it or in a user message of its own (/health.template.roles.system_inside says where, system_measured how many variables of the template, each only as true and as false, and combinations of them the server measured it with). The prompt in front of it stays the same, so the prompt cache holds, but behind an answer at the end it counts as a new question, for which some templates drop earlier reasoning.">It reaches the model where it stands</span> |
| `messages`: a turn that the server sent out | the message, the blocks or the items as they came; a chat message has no order of its parts, so reasoning counts as first, then the text, then the calls | <span class="hint" tabindex="0" data-tip="Reasoning, text and calls stand in the prompt in the order the model wrote them, as far as its template can write that; a template that takes no reasoning gets none, and Gemma 4 with preserve_thinking none of an earlier turn that has text and a call. /health.template says where text in front of a call goes (text_before_a_call), what becomes of reasoning (earlier_reasoning) and which edits of the template are active (edits).">It comes back as the model wrote it</span> |
| `messages`, `tools`: half of a character | a text cut inside an emoji, such as `\ud83d` alone | <span class="hint" tabindex="0" data-tip="A client that shortens a text can leave one, and the history comes back with every request; the log names the field once per run. In prompt, a stop string, the name of a tool and chat_template_kwargs it is a 400.">The model reads U+FFFD in its place</span> |
| `cache_control` | object | <span class="hint" tabindex="0" data-tip="The prompt cache checkpoints every message boundary on its own. usage.cache_read_input_tokens reports the hits.">Accepted; the prompt cache works without it</span> |
| `max_completion_tokens`<br>`max_tokens` | integer ≥ 1 | <span class="hint" tabindex="0" data-tip="Generated tokens for this call. max_tokens is the older OpenAI name and is accepted as the same thing; when both are sent, max_completion_tokens counts. A small limit is served as sent. Refused are a context that cannot hold the answer&#x27;s reserve and, on a model that opens its reasoning as a message of its own and has no switch in its template (gpt-oss, Muse), a limit in which that reserve leaves no room for the smallest reasoning block.">Generated tokens for this call.</span> |
| `max_prompt_tokens` | integer ≥ 1 | <span class="hint" tabindex="0" data-tip="A prompt cap for this call; it may only lower the server&#x27;s.">A prompt cap for this call</span> |
| `max_reasoning_tokens`<br>`thinking_token_budget`<br>`reasoning.max_tokens` | integer ≥ 0 | <span class="hint" tabindex="0" data-tip="Reasoning tokens the think block may take; at the budget the block is closed by force, once a character or a tool call opener the model began is whole (up to 3 tokens over the budget for a character, the opener&#x27;s length less 2 for an opener), and the answer keeps min_response_tokens. A budget above 0 switches thinking on, unless the request switches it off; a budget of 0 switches it off. The first name wins when several are sent. A model that opens its reasoning as a message of its own and has no switch in its template (gpt-oss, Muse) refuses a budget below its smallest block with 400; the error names every change the request needs, the bound under its first name.">Reasoning tokens the think block may take</span> |
| `min_response_tokens` | integer ≥ 0 | <span class="hint" tabindex="0" data-tip="Tokens kept for the answer after the think block. A model that opens its reasoning as a message of its own and has no switch in its template (gpt-oss, Muse) refuses a request whose reserve leaves no room for the smallest reasoning block with 400; the error names the limit that leaves room, or the reserve that does, and the server&#x27;s flags where its context cannot hold that room.">Tokens kept for the answer after the think block.</span> |
| `reasoning_effort`<br>`reasoning.effort` | `none` / `off` / `false`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` / `ultra`; also a level that only the model's template knows | <span class="hint" tabindex="0" data-tip="none turns thinking off; a thinking model that cannot switch it off refuses the request with 400 (see enable_thinking). Otherwise the word switches thinking on and reaches the template the way the template takes it, measured at load (/health.reasoning.effort): a template that checks the word gets it when it is in its set, else the nearest rung it accepts (up first, then down); a template that takes the word unchecked gets it as sent; a template without the kwarg gets nothing. A word the template still rejects at request time is retried through its neighbours. /v1/messages takes the word as output_config.effort, and there it says only how much the model thinks: thinking says whether, so the word lifts no default that switched thinking off, and none, off and false are a 400. A request that switches thinking off beside a word gets thinking off, and the template no word. A word in chat_template_kwargs or --chat-template-args is read the same way. Qwen4's format has the word off as its switch: there a default from --chat-template-args yields to the request's own switch or word, and a request that switches thinking off and names a level (or switches it on and says off), or that sends its switch or its word both at the top and in chat_template_kwargs with two different values, is refused with 400. The first name wins when both are sent, for every model, Qwen4 included.">`none` turns thinking off</span> |
| `include` | `["reasoning.encrypted_content"]` on `/v1/responses` | <span class="hint" tabindex="0" data-tip="Without store, some clients send reasoning back only in this field. It holds the text itself, base64 behind the word beam-text, and is there with reasoning.summary too.">A reasoning item also has its text in `encrypted_content`</span> |
| `reasoning.summary` | `auto`, `concise`, `detailed` on `/v1/responses` | <span class="hint" tabindex="0" data-tip="The whole reasoning goes out as the summary, not in content: some clients, such as the AI SDK, show nothing else. The model writes no shorter text for concise, and the log says so.">The reasoning stands in `summary`</span> |
| `enable_thinking` | boolean, the numbers `1` / `0` (also `1.0` / `0.0`), or the words `true` / `false`, `yes` / `no`, `on` / `off`, `1` / `0`, `t` / `f`, `y` / `n` in any case; `null` is the same as no field; any other value is a 400 | <span class="hint" tabindex="0" data-tip="Thinking on or off for this call; handed to the template. Left out, an effort word other than output_config.effort or a reasoning budget above 0 switches it on; without those the model&#x27;s chat template decides (/health.reasoning.default says what holds, and who decided). A switch in chat_template_kwargs or --chat-template-args is read the same way, also under the name thinking. Switched on, it lifts a server --max-reasoning-tokens 0 (an effort word other than output_config.effort and Messages&#x27; thinking.type enabled do the same). A thinking model that has no switch in its template (gpt-oss, Muse) refuses thinking off with 400; the error names the fields that limit its reasoning instead.">Thinking on or off for this call</span> |
| `chat_template_kwargs` | object | Extra variables for the template render, on top of `--chat-template-args` and the aliases above; a key sent as `null` counts as not sent. The renderer's own settings, such as `chat_template`, `truncation` and `padding`, are a 400 unless they ask for what the server does anyway; the tokenizer's special tokens, such as `bos_token`, are a 400, and so is a `reasoning_effort` that is neither a word nor a boolean. A `thinking_budget` that the template does not read counts as `max_reasoning_tokens`. |
| `temperature` | 0-2 | Sampling temperature; 0 is greedy. |
| `top_p` | 0-1 | Nucleus sampling. |
| `top_k` | integer (0 or -1 = off) | Top-k sampling. |
| `min_p` | 0-1 | Min-p sampling. |
| `min_tokens_to_keep` | integer ≥ 1 | Tokens `min_p` may never filter away. |
| `xtc_probability` | 0-1 | <span class="hint" tabindex="0" data-tip="Exclude-top-choices sampling; eos and newline are never cut.">Exclude-top-choices sampling</span> |
| `xtc_threshold` | 0-0.5 | The probability above which a token counts as a top choice. |
| `seed` | integer | A seeded call samples with its own random key, so it repeats. |
| `repetition_penalty` | ≥ 0.01 (1 = off) | Sign-aware multiplicative penalty on tokens seen in the last *n*. |
| `repetition_context_size` | integer ≥ 1 (20) | The *n* the repetition penalty looks back. |
| `presence_penalty` | -2 to 2 | Additive penalty on tokens present in the last *n*. |
| `presence_context_size` | integer ≥ 1 (20) | The *n* the presence penalty looks back. |
| `frequency_penalty` | -2 to 2 | Additive penalty in proportion to how often a token appeared in the last *n*. |
| `frequency_context_size` | integer ≥ 1 (20) | The *n* the frequency penalty looks back. |
| `logit_bias` | object, token id → -100 to 100 | Added to the logits of those ids at every step. |
| `logprobs` | boolean | Log-probabilities per token. |
| `top_logprobs` | integer 0-20 | The most likely alternatives per token; needs `logprobs: true`. |
| `stop` | string or list of strings | <span class="hint" tabindex="0" data-tip="They count in the text of the answer, not in reasoning, a tool call or a marker, and not as the bare line breaks in front of the answer. The model&#x27;s eos ids always end it.">Sequences that end the answer</span> |
| `tools` | list of function tools, on `/v1/responses` also in a `namespace` | <span class="hint" tabindex="0" data-tip="Tools the template renders and the answer is parsed for; one of a namespace has the name of both for the model, and its call comes back with the two apart. A model whose template takes no tools (/health.capabilities.tools) refuses them with 400, and so is a request refused whose prompt the template would write without them.">Tools the template renders and the answer is parsed for.</span> |
| `tool_choice` | `auto` or `none` | <span class="hint" tabindex="0" data-tip="none sends no tools; other values are refused.">`none` sends no tools</span> |
| `stream` | boolean | <span class="hint" tabindex="0" data-tip="While a request waits, an event without content goes out every 5 seconds. On /v1/messages a message_delta without a stop reason is one of them, after 480 seconds before the first token or 240 between two blocks; LiteLLM&#x27;s anthropic provider takes it for the end, its openai provider has none.">Server-sent events, also while a request waits</span> |
| `stream_options.include_usage` | boolean | With `stream`, the last event carries `usage`. |

A field that the API of the endpoint has and the server cannot serve is a 400 with the reason. A field that it does not have is ignored, and the log names it once per run.

| Field | What happens |
|---|---|
| `n` or `best_of` above 1, `suffix` | 400: one answer per request, and no inserted text |
| `response_format`, `text.format`, `output_config.format` or `output_format` other than `text` | 400: structured output is an extra |
| `defer_loading: true` of a tool | 400: there is no tool search |
| A tool of type `web_search` on `/v1/responses` | Left out and logged: agents offer it on their own |
| A tool of another type, such as `custom` or `file_search` | 400, also with `tool_choice: none`: the server takes functions only |
| An image, where the server reads none | In a tool result a note with its type stands in its place, and the log says why; on `/v1/chat/completions` that is an image in a `tool` message. An image in a user message is a 400, also when it comes from a tool. |
| `echo` with `logprobs` | 400: no log probabilities for the prompt |
| `store: true`, `background: true`, `previous_response_id`, `conversation`, `thread`, an `item_reference` in `input` | 400: the server keeps no state. With `store: false`, a client sends the items in place of references. |
| `service_tier` or `speed` other than the standard one | 400: one tier for every request |
| `truncation: auto`, `context_management` that takes something out | 400: the input is never shortened |
| `thinking.display` | `omitted` gives a thinking block without its text; its signature holds the reasoning for the next turn. `summarized` gives the whole reasoning, and the log says so. `updates` and `titles` are a 400. |
| `parallel_tool_calls: false`, `tool_choice.disable_parallel_tool_use: true` | Ignored and logged: the model decides how many calls a turn has |
| `prompt_cache_retention`, `prompt_cache_options.ttl` | Ignored and logged: the prompt cache keeps an entry until it needs the room |
| `strict` and `eager_input_streaming` of a tool, `is_error` of a tool result, `detail` of an image | Ignored and logged: common clients send them on their own |
| `functions`, `function_call` | 400: `tools` and `tool_calls` are their newer names |
| A field of another endpoint, such as `max_completion_tokens` on `/v1/completions` | Ignored and logged, with what this endpoint calls it |
| Any other field | Ignored and logged |

## Checkpoint: what the model ships

A standard MLX checkpoint can carry settings of its own:

- **`generation_config.json`** - its sampling values become the server's defaults, below the flags and above mlx-lm's own; `do_sample: false` means greedy.
- **The chat template** - tool-call markers are inferred from the template that renders, think markers from the vocabulary. `--chat-template` replaces it; `--use-default-chat-template` gives a model without one plain ChatML. A Qwen4 MoE checkpoint has no template: its format is built into the engine, also for a prompt with images, the tokenizer and processor code it ships never runs (with `--trust-remote-code` neither), and `--chat-template` is refused at start.
- **A KV profile** - bits per layer, as a list or an object, read only through `--kv-config`. Listed layers take their bits, the rest follow `--kv-bits`. Under `--kv-prefill auto` the prefill mode comes from the profile, else from the mode the package was measured with (the manifest's file, SHA-256 checked), else it is `exact`; `--kv-prefill exact` and `quantized` beat both.
- **A draft head** - named by the manifest (`parts.mtp`, SHA-256 checked), else by `mtp_file` in `config.json`, else found in the shards (Qwen's and Qwen4 MoE's `mtp.*` tensors, GLM-4.7 / DeepSeek's NextN layer). Used only with `--draft-model bundled`; a checkpoint that bundles one says so when started without it. Its bits come from the manifest, else `config.json`, else it is quantized to 4 bits at load; a Qwen4 MoE head is read module by module at the packing its tensors have.
- **A package manifest** - `extras/manifest.json` in the B.E.A.M. package layout names the draft head and the KV profile, each with file and SHA-256. The start stops at a layout version that beam does not read, and names both versions. A plain checkpoint has none.
- **The mlx-beam a package needs** - in the manifest's block `mlx_beam`. An mlx-beam older than `runs_from` does not start and names both versions, before the weights are fetched. One older than `full_from` starts, and the log names that version. The package's own `note` stands behind either message. A development build counts as the release its number leads to; where that is older than `runs_from`, it starts with a warning. What is missing or `null` is not checked.
- **How beam works best with the model** - `choices` in the same block. What you set comes first, then the manifest, then what beam knows about the model family, then a safe default. `decode_buffer` holds three whole numbers: `operations` and, in millions, `elements`, the limits of a GPU command buffer in a decode step, and `kv_bytes`, the size of the KV cache up to which they hold; beam takes them up to what was measured, 200, 200 and 5191499776. A choice that this mlx-beam does not know or cannot follow does not stop the start: the next in the order decides, and the log and `/health.package.not_used` give the reason.

`/health` shows what was built from all of this: the KV layout per layer, batching and cache settings, the draft head and its counters, the weights left on disk and their reads, what of a package this mlx-beam does not know or cannot do, and every default with its source.
