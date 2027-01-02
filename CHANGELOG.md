# Changelog

All notable changes to mlx-beam. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
PEP 440 with SemVer meaning (`0.y` may break, `0.y.z` fixes).

## [Unreleased]

### Added
- `--compatibility-mode reasoning` takes what comes nearest where a request asks for
  thinking that the model does not have; the header `x-mlx-beam-adjusted`, the log and
  `/health` say so ([#203](https://github.com/p4ik/mlx-beam/pull/203))
- `--compatibility-mode all` also ignores a field without which the answer is whole, such
  as `service_tier`, and gives a model without vision a note for an image
  ([#205](https://github.com/p4ik/mlx-beam/pull/205))
- `/v1/chat/completions` reads `thinking`, as `/v1/messages` does: `type` says whether
  the model thinks, and `budget_tokens` is its budget for that
  ([#200](https://github.com/p4ik/mlx-beam/pull/200))
- `--exact-verify on` takes Qwen4 MoE: with drafts a request that runs alone gets what
  the model writes without them ([#213](https://github.com/p4ik/mlx-beam/pull/213))
- `--decode-concurrency` takes `auto`, the default: 8 requests, or one with
  `--exact-verify on`; `/health.batching` names the reason
  ([#215](https://github.com/p4ik/mlx-beam/pull/215))
- `parallel_tool_calls: false`, and `disable_parallel_tool_use` on `/v1/messages`, give at
  most one tool call: the answer ends behind the first
  ([#217](https://github.com/p4ik/mlx-beam/pull/217))
- `--kv-bits` takes Qwen4 MoE and MiniMax M3: the keys and values of their attention are
  quantized, those of the indexer are not
  ([#220](https://github.com/p4ik/mlx-beam/pull/220))
- `--max-memory-bytes` limits the memory of the process, but for images and large waiting
  requests: near it stored prefixes go, then new prompts wait, then the youngest
  answers pause
  ([#224](https://github.com/p4ik/mlx-beam/pull/224))

### Changed
- An answer has at most 32,768 tokens, or what the context leaves, where neither the
  request nor `--max-completion-tokens` says otherwise; it had 512
  ([#211](https://github.com/p4ik/mlx-beam/pull/211))
- An effort level that the model does not have, and thinking on for a model that does
  not think, are refused; beam took the nearest level, or ignored the field
  ([#203](https://github.com/p4ik/mlx-beam/pull/203))
- The start stops where a value of the server asks for such a level, or switches off a
  model that always thinks ([#203](https://github.com/p4ik/mlx-beam/pull/203))
- `--ngram-table ssd` replaces `--stream-ngram-table`; with `auto`, the default, the
  package can name the place in its manifest, and `/health.ngram_table` says who
  decided ([#206](https://github.com/p4ik/mlx-beam/pull/206))
- `/v1/messages` refuses a `thinking` that contradicts a switch in
  `chat_template_kwargs` of the same request
  ([#201](https://github.com/p4ik/mlx-beam/pull/201))
- A PNG with two headers is refused ([#197](https://github.com/p4ik/mlx-beam/pull/197))
- The stop strings of a request may hold 16,384 characters in all, and `metadata` on
  Responses 16 strings of up to 512, as at OpenAI
  ([#198](https://github.com/p4ik/mlx-beam/pull/198))
- `/health.template.control_tokens` says when a request was only checked, and names a
  control token that the vocabulary has as ordinary text
  ([#202](https://github.com/p4ik/mlx-beam/pull/202))
- With a chat template that cannot be traced, the name of a control token in a text is
  refused also where the template leaves that text out
  ([#202](https://github.com/p4ik/mlx-beam/pull/202))
- A tool call that names an unknown tool or does not fit its schema goes to the client as
  the model wrote it, so an agent can answer with the error
  ([#212](https://github.com/p4ik/mlx-beam/pull/212))
- `--exact-verify on` replaces `kernels`. It runs one request at a time, also without
  drafts, and refuses drafts for a model that it does not reach, such as one with a
  sliding window
  ([#213](https://github.com/p4ik/mlx-beam/pull/213),
  [#215](https://github.com/p4ik/mlx-beam/pull/215))
- An answer with drafts from a head is written faster: their check is built while the GPU
  drafts
  ([#214](https://github.com/p4ik/mlx-beam/pull/214))

### Fixed
- `/v1/messages` failed with an error of the server for Qwen4 where `thinking` was among
  the `--chat-template-args` and a request switched it off with an effort word
  ([#201](https://github.com/p4ik/mlx-beam/pull/201))
- What a request sends for the chat template stayed in memory until its answer was
  done, and small bodies with images on `count_tokens` did not count in `/health.room`
  ([#198](https://github.com/p4ik/mlx-beam/pull/198))
- A grey or 16-bit RGB PNG with a transparent color failed, or kept that color, when
  its header was not its first block ([#197](https://github.com/p4ik/mlx-beam/pull/197))
- An answer of gpt-oss that names no channel no longer begins with `<|message|>`
  ([#199](https://github.com/p4ik/mlx-beam/pull/199))
- `/health.reasoning.close_tokens` was empty for a model whose block beam closes in the
  usual way ([#199](https://github.com/p4ik/mlx-beam/pull/199))
- An image with a row of more than 33,554,424 pixels, too long for Pillow in some
  formats, is refused with the reason, not with an error of the server
  ([#199](https://github.com/p4ik/mlx-beam/pull/199))
- A control token that a chat template writes through `tojson` could be read as text
  ([#202](https://github.com/p4ik/mlx-beam/pull/202))
- A control token that a chat template takes apart into characters could be read as text
  ([#204](https://github.com/p4ik/mlx-beam/pull/204))
- With a renderer that has no chat template of its own, such as mistral-common, thinking
  off, and a reasoning budget of 0, had no effect where the model thinks by default
  ([#208](https://github.com/p4ik/mlx-beam/pull/208))
- The reasoning of a model that mistral-common renders stood in the answer, between its
  marks, and no budget bounded it ([#208](https://github.com/p4ik/mlx-beam/pull/208))
- A Mistral checkpoint with a `tekken.json` did not get the maker's system prompt in a
  chat without one, as the chat template or `SYSTEM_PROMPT.txt` gives it
  ([#209](https://github.com/p4ik/mlx-beam/pull/209))
- A Mistral model that its default system prompt makes think, such as Ministral 3
  Reasoning, counted as a model without thinking
  ([#209](https://github.com/p4ik/mlx-beam/pull/209))
- Thinking that a request asked for beside a system prompt of its own had no effect on
  such a Mistral model; the maker's instructions now stand behind that prompt
  ([#210](https://github.com/p4ik/mlx-beam/pull/210))
- With `--exact-verify kernels` a block of drafts could still round in another way than
  single tokens, such as with weights that are not packed or where the context passes
  1,024 tokens ([#213](https://github.com/p4ik/mlx-beam/pull/213))
- Under `--exact-verify kernels` a conversation from `--prompt-cache-dir` went on from
  what the fast verify of an earlier run had left
  ([#213](https://github.com/p4ik/mlx-beam/pull/213))
- With a reasoning budget of 0, `count_tokens` and the check of the context took the
  prompt with thinking on, not the one without it that runs
  ([#216](https://github.com/p4ik/mlx-beam/pull/216))
- The log held the beginning of a tool call that could not be read, with the values of
  its arguments ([#217](https://github.com/p4ik/mlx-beam/pull/217))
- The memory of a large request body goes back to the system once it is read
  ([#218](https://github.com/p4ik/mlx-beam/pull/218))
- Several requests at once to MiniMax M3 could read other parts of their prompts than
  each alone ([#219](https://github.com/p4ik/mlx-beam/pull/219))
- Attention over a quantized KV cache could give NaN in float16 where a prompt is read
  beside one that is more than 512 tokens longer
  ([#220](https://github.com/p4ik/mlx-beam/pull/220))
- A KV profile with bits that a layer cannot take was silently followed in part: now the
  start stops, or the log says so for a sliding window
  ([#223](https://github.com/p4ik/mlx-beam/pull/223))
- With Pillow 13.1, ordinary WebP files and some 16-bit PNG files could not be read, and
  the transparent colors of some PNG palettes did not stand on white
  ([#226](https://github.com/p4ik/mlx-beam/pull/226))

## [0.1.0a14] - 2026-12-26

### Added
- A package can name in its manifest how beam works best with its model, such as the
  size of its GPU work; `/health.package` says what beam cannot follow
  ([#160](https://github.com/p4ik/mlx-beam/pull/160))
- `/v1/messages` takes a system message inside the conversation, as Claude Code
  sends it; `/health.template.roles.system_inside` says where the prompt has it
  ([#141](https://github.com/p4ik/mlx-beam/pull/141))
- `/health.template.roles.system_measured` counts the variables of the chat
  template and their combinations with which the server measured these places
  ([#141](https://github.com/p4ik/mlx-beam/pull/141))
- `/health.reasoning.close_tokens_with_tools` shows what ends the reasoning at a
  spent budget when the request has tools
  ([#182](https://github.com/p4ik/mlx-beam/pull/182))
- `/health.template` says how earlier turns come back: where text in front of a
  tool call goes, what becomes of reasoning, and which edits of the chat template
  are active
  ([#148](https://github.com/p4ik/mlx-beam/pull/148))
- The model goes on with an answer that the client begins, on chat completions with
  `continue_final_message` ([#171](https://github.com/p4ik/mlx-beam/pull/171))
- `/health.reasoning.default` says whether a request that names nothing about
  thinking gets it or is refused, and whether a flag or the chat template decided
  ([#144](https://github.com/p4ik/mlx-beam/pull/144))
- `/v1/messages` and `/v1/responses` say in `repair_actions` of the answer what was
  repaired in its tool calls, and the log names each repair
  ([#149](https://github.com/p4ik/mlx-beam/pull/149))
- Codex works with the server: `/v1/responses` takes tools in a `namespace` and
  leaves out the `web_search` tool, which the log names
  ([#154](https://github.com/p4ik/mlx-beam/pull/154))
- `/v1/messages` takes a `context_management` that keeps all thinking, as Claude
  Code sends it ([#137](https://github.com/p4ik/mlx-beam/pull/137))
- `/v1/responses`: with `reasoning.summary`, the reasoning goes out in `summary` in
  place of `content`, and with it or `include` also in `encrypted_content`, where the
  AI SDK reads them
  ([#166](https://github.com/p4ik/mlx-beam/pull/166))

### Changed
- The model's chat template decides whether it thinks when a request says nothing:
  Gemma 4 thinks only when asked, by `enable_thinking`, an effort word, a budget or
  `thinking` on `/v1/messages`
  ([#144](https://github.com/p4ik/mlx-beam/pull/144))
- A reasoning budget above 0 in a request switches thinking on, also where
  `--chat-template-args` switched it off
  ([#144](https://github.com/p4ik/mlx-beam/pull/144))
- A `thinking_budget` in `chat_template_kwargs` or `--chat-template-args` limits the
  thinking as `max_reasoning_tokens` does, unless the chat template reads it itself
  ([#144](https://github.com/p4ik/mlx-beam/pull/144))
- `output_config.effort` with `none`, `off` or `false` is now a 400: on `/v1/messages`
  `thinking` switches thinking off
  ([#144](https://github.com/p4ik/mlx-beam/pull/144))
- A `thinking_budget` in `chat_template_kwargs` that is no whole number of at least 0
  is now a 400, and in `--chat-template-args` it stops the start
  ([#144](https://github.com/p4ik/mlx-beam/pull/144))
- A system message between a tool call and its result is now a 400 on
  `/v1/chat/completions` ([#141](https://github.com/p4ik/mlx-beam/pull/141))
- Devstral and Mistral Small 3.2: an earlier assistant turn with neither text nor a
  tool call, such as reasoning alone, is left out of the prompt; it was a 400
  ([#148](https://github.com/p4ik/mlx-beam/pull/148))
- Assistant text at the end of `/v1/messages` is now the beginning of the answer,
  with no reasoning in front of it; a text that the chat template changes is a 400
  ([#171](https://github.com/p4ik/mlx-beam/pull/171))
- `add_generation_prompt: false` on chat completions without
  `continue_final_message` is now a 400
  ([#171](https://github.com/p4ik/mlx-beam/pull/171))
- `/health.tools` says in `values_on_lines`, and the start log too, whether the
  template puts each value of a tool call on lines of its own
  ([#134](https://github.com/p4ik/mlx-beam/pull/134))
- Qwen3-Coder: a call comes back as text when a parameter has a blank in its name
  and the tool does not declare it
  ([#134](https://github.com/p4ik/mlx-beam/pull/134))
- `/health.reasoning` has no `answer_opener_tokens`, and `switch` is `null` for
  gpt-oss ([#104](https://github.com/p4ik/mlx-beam/pull/104))
- A tool call comes back as text when a value fits no type of its parameter or,
  outside JSON, a parameter is repeated or cut or text is left over
  ([#129](https://github.com/p4ik/mlx-beam/pull/129))
- A JSON list or object for a tool parameter that also takes text always arrives as
  one; Qwen gave text, as did Muse, MiniMax and MiniCPM in some schemas
  ([#129](https://github.com/p4ik/mlx-beam/pull/129))
- GLM, Muse, MiniMax, LongCat, MiniCPM and Qwen4: a number or a boolean for a tool
  parameter that also takes any text stays the text the model wrote
  ([#129](https://github.com/p4ik/mlx-beam/pull/129))
- Muse: a value for a tool parameter without a type is read as JSON, so `5` is a
  number and no text
  ([#129](https://github.com/p4ik/mlx-beam/pull/129))
- Muse: `null` for a tool parameter of the types `string` and `null` arrives as null,
  not as the text
  ([#129](https://github.com/p4ik/mlx-beam/pull/129))
- Muse: a tool with a name under which the model writes its own messages (`user`,
  `self`, an empty name, on Muse 1.5 also `commentary`) is a 400. Rename it.
  ([#123](https://github.com/p4ik/mlx-beam/pull/123))
- gpt-oss and Muse: two messages to the user in one answer are apart, by a line
  break on chat and as a block or item each on `/v1/messages` and `/v1/responses`
  ([#148](https://github.com/p4ik/mlx-beam/pull/148))
- gpt-oss and Muse: two text blocks of an earlier turn on `/v1/messages` are two
  messages in the prompt, unless one of them has `citations`
  ([#148](https://github.com/p4ik/mlx-beam/pull/148))
- Muse: a tool result has the name of the tool that its `tool_call_id` belongs to,
  not the `name` of the message
  ([#148](https://github.com/p4ik/mlx-beam/pull/148))
- Muse: `recipient` and `end_turn` in an assistant message of a request are no longer
  read; the server says itself which part of a turn a message is
  ([#148](https://github.com/p4ik/mlx-beam/pull/148))
- `--prefill-slice` is `auto` by default: a prompt is read in calls sized by the time
  they take, and a number still sets the most
  ([#179](https://github.com/p4ik/mlx-beam/pull/179))
- `/health.prefill_valve.last_call` replaces `bytes_per_token`: what the last prefill
  call was expected to take, and what it took
  ([#179](https://github.com/p4ik/mlx-beam/pull/179))
- A stop string that names a marker the answer does not show, such as `</think>`
  or `<tool_call>`, does not end the answer; `/v1/completions` shows markers and
  ends at them ([#167](https://github.com/p4ik/mlx-beam/pull/167))
- `/health.speculative` names in `reason` why a batch width runs plain steps,
  also while no pause does; the depth of that width is then 0
  ([#121](https://github.com/p4ik/mlx-beam/pull/121))
- `in_flight` in `/health` and `/metrics` leaves out requests whose prompt waits for
  its turn: they are only in `queued`. Check both for an idle server.
  ([#143](https://github.com/p4ik/mlx-beam/pull/143))
- Python API: `ChainedProposer` refuses two parts of the same kind
  ([#143](https://github.com/p4ik/mlx-beam/pull/143))
- Python API: a proposer that hands out more drafts than it was asked for has them
  cut, unless it sets `free_depth`
  ([#143](https://github.com/p4ik/mlx-beam/pull/143))
- The first chunk of a stream can be empty, while the request waits: it is not the
  first token any longer ([#146](https://github.com/p4ik/mlx-beam/pull/146))
- Qwen4 MoE writes answers faster: Metal kernels of our own compute the experts,
  hyper-connections and linear attention, and `/health.kernels` counts the blocks that
  can run in them
  ([#176](https://github.com/p4ik/mlx-beam/pull/176),
  [#184](https://github.com/p4ik/mlx-beam/pull/184),
  [#189](https://github.com/p4ik/mlx-beam/pull/189))
- Python API: `ResultStream` has no `progress` any longer
  ([#146](https://github.com/p4ik/mlx-beam/pull/146))
- Answers are written faster: the server no longer waits for the KV cache after
  every step ([#122](https://github.com/p4ik/mlx-beam/pull/122))
- New prompts are read faster on models with linear attention, such as Qwen4 MoE and
  Qwen3.5: its layers get no mask where there is no padding
  ([#174](https://github.com/p4ik/mlx-beam/pull/174))
- With `--stream-ngram-table`, prompts are read and answers are written faster, most
  of all when the table's rows are not in the file cache of macOS yet
  ([#145](https://github.com/p4ik/mlx-beam/pull/145),
  [#147](https://github.com/p4ik/mlx-beam/pull/147))
- An image takes less time in the vision tower of Qwen3-VL, Qwen3.5, Qwen3.8 and
  Qwen4 ([#185](https://github.com/p4ik/mlx-beam/pull/185))
- Several requests at once run faster on GLM-4.7-Flash, DeepSeek-V3, Kimi Linear
  and other models with latent attention (MLA), but not on Mistral Small 4
  ([#169](https://github.com/p4ik/mlx-beam/pull/169))
- `--exact-verify kernels` stops the start for DeepSeek-V3, GLM-4.7-Flash and other
  models with latent attention (MLA): the exact kernels do not reach it
  ([#172](https://github.com/p4ik/mlx-beam/pull/172))
- GLM-4.7-Flash reads long prompts with much less memory, and faster on an M5
  ([#180](https://github.com/p4ik/mlx-beam/pull/180))
- On an M5, models with latent attention (MLA) check drafts and read the short rest of
  a long prompt much faster ([#180](https://github.com/p4ik/mlx-beam/pull/180))
- Qwen4: `tiktoken` 0.13.0 or later is required, and encodes the prompt faster
  ([#130](https://github.com/p4ik/mlx-beam/pull/130))
- `beam serve` stops before it fetches or reads the weights when the model cannot
  carry a flag, such as `--kv-bits`, `--lookup` or `--draft-model bundled`, and
  gives the reason
  ([#131](https://github.com/p4ik/mlx-beam/pull/131))
- `beam serve` stops before it fetches the weights when it cannot read their
  quantization format, such as FP8, or AWQ with 8 bits
  ([#131](https://github.com/p4ik/mlx-beam/pull/131))
- `beam serve` stops when it cannot read the model's `generation_config.json`, or
  when an end token in it is no token of the model
  ([#138](https://github.com/p4ik/mlx-beam/pull/138))
- `beam serve` stops when an end token in `config.json` is no token id of the model,
  and names the entry
  ([#160](https://github.com/p4ik/mlx-beam/pull/160))
- The server does not start when its own limits refuse every chat request that names
  none, such as `--min-response-tokens 512` on gpt-oss without
  `--max-completion-tokens` ([#131](https://github.com/p4ik/mlx-beam/pull/131))
- `beam serve` refuses an empty value, a flag without the one it belongs to, such
  as `--kv-group-size` without `--kv-bits`, and an unknown name in a KV profile or
  `--chat-template-args` ([#131](https://github.com/p4ik/mlx-beam/pull/131))
- `--chat-template` refuses a text or a file that is no Jinja template
  ([#131](https://github.com/p4ik/mlx-beam/pull/131))
- Requests with images use the chat template of the text path, not the processor's:
  without a place for images it is a 400; `--chat-template-args` for the
  processor's stop the start
  ([#148](https://github.com/p4ik/mlx-beam/pull/148))
- An image in a tool result is no longer a 400 on a server that reads no images: the
  model gets a note in its place
  ([#151](https://github.com/p4ik/mlx-beam/pull/151))
- A broken image in a tool result, or any with a prompt format that takes none
  there, such as Devstral's, is no longer a 400: the model gets a note
  ([#181](https://github.com/p4ik/mlx-beam/pull/181))
- `/health.vision` is no longer `null` where the vision package is missing or does
  not serve the checkpoint: it has the reason, as has the error for an image
  ([#151](https://github.com/p4ik/mlx-beam/pull/151))
- `--allowed-origins`, `--allowed-hosts` and `--api-key` refuse a value that no
  request can match. Write an origin as `https://app.example`, without a slash at
  the end. ([#131](https://github.com/p4ik/mlx-beam/pull/131))
- `beam serve` fetches an image part in a file of its own only with a vision package
  of this release or later that serves it, also when installed later
  ([#135](https://github.com/p4ik/mlx-beam/pull/135),
  [#156](https://github.com/p4ik/mlx-beam/pull/156))
- A tokenizer with code of its own is refused without `--trust-remote-code`; the
  server no longer asks on the terminal
  ([#156](https://github.com/p4ik/mlx-beam/pull/156))
- `beam serve` fetches the Python files of a repository only with
  `--trust-remote-code`, and a start without a network does not ask for them
  ([#156](https://github.com/p4ik/mlx-beam/pull/156))
- `huggingface_hub` 1.32.0 or later is required
  ([#135](https://github.com/p4ik/mlx-beam/pull/135))
- A checkpoint in the B.E.A.M. package layout loads only in a layout version that
  beam reads; for any other the start stops and names both versions
  ([#133](https://github.com/p4ik/mlx-beam/pull/133))
- The manifest that `config.json` names has to be a file inside the package
  ([#133](https://github.com/p4ik/mlx-beam/pull/133))
- `--kv-bits` alone says how the KV cache is quantized: `auto`, `bundled`, `4`, `8`,
  `off` or the path of a profile. `--kv-config` is gone; give its file to `--kv-bits`.
  ([#164](https://github.com/p4ik/mlx-beam/pull/164))
- A valid KV profile in a package's manifest that fits the model is used without a
  flag; else the log and `/health` say why. `--kv-bits off` prevents it.
  ([#164](https://github.com/p4ik/mlx-beam/pull/164))
- `--kv-group-size` beside a KV profile stops the start, and layers that a list leaves
  out keep full precision
  ([#164](https://github.com/p4ik/mlx-beam/pull/164))
- A checkpoint no longer starts when its manifest, `model_file` or tokenizer names a
  file outside its folder; a draft head or image part there is not read
  ([#164](https://github.com/p4ik/mlx-beam/pull/164))
- A package that needs a newer mlx-beam stops the start with the version to update
  to; where only a part is missing, the log says so
  ([#160](https://github.com/p4ik/mlx-beam/pull/160))
- `--kv-prefill` takes `auto`, its default: what the package measured, else `exact`; a
  measured mode that beam does not know no longer stops the start
  ([#160](https://github.com/p4ik/mlx-beam/pull/160))
- A `repetition_penalty` below 0.01, and `NaN` or `1e999` anywhere in a request,
  are now a 400 ([#136](https://github.com/p4ik/mlx-beam/pull/136))
- A tool schema whose `required` or `type` is malformed, `tools` on
  `/v1/responses` that is no list, such as `{}`, and JSON nested deeper than 1000
  levels are now a 400 ([#136](https://github.com/p4ik/mlx-beam/pull/136),
  [#158](https://github.com/p4ik/mlx-beam/pull/158))
- A `function` in a tool on `/v1/responses` that is no object is now a 400
  ([#149](https://github.com/p4ik/mlx-beam/pull/149))
- A tool on `/v1/responses` that the server cannot offer, such as one of the type
  `custom`, is now a 400 also with `tool_choice: none`
  ([#154](https://github.com/p4ik/mlx-beam/pull/154))
- `/v1/responses`: `error.code` of a failed response is now a code of OpenAI's, such
  as `server_error`, the `error` event keeps the server's own, and `sequence_number`
  begins with 0 ([#149](https://github.com/p4ik/mlx-beam/pull/149))
- `/v1/responses`: an object as the output of a tool reaches the model as it is
  written, `ä` and not `\u00e4` ([#158](https://github.com/p4ik/mlx-beam/pull/158))
- Half of an emoji in `prompt`, a stop string, the name of a tool or
  `chat_template_kwargs` is now a 400 on every model
  ([#158](https://github.com/p4ik/mlx-beam/pull/158))
- A KV profile that gives a layer other bits than the shared cache it reads, as in
  Gemma 4 E2B and E4B, is refused; before, the bits were ignored
  ([#165](https://github.com/p4ik/mlx-beam/pull/165))
- Kimi Linear, Lille, PLaMo 3 and Youtu-LLM: a prompt longer than the model's
  context is now a 400 ([#136](https://github.com/p4ik/mlx-beam/pull/136))
- Qwen4 MoE and GLM-4.7-Flash write answers faster while their KV cache is not too
  large: a step sends more work to the GPU at once, and
  `/health.batching.decode_buffer` names its limits
  ([#139](https://github.com/p4ik/mlx-beam/pull/139))
- `beam serve` does not start when `MLX_MAX_OPS_PER_BUFFER` or
  `MLX_MAX_MB_PER_BUFFER` is set to a text that is no whole number
  ([#139](https://github.com/p4ik/mlx-beam/pull/139))
- Minimum mlx version raised from 0.32.4 to 0.32.5
  ([#139](https://github.com/p4ik/mlx-beam/pull/139))
- A known field that the server cannot serve, such as `store: true`,
  `verbosity: low` or `echo` with `logprobs`, is now a 400 with the reason on
  every API
  ([#137](https://github.com/p4ik/mlx-beam/pull/137))
- A JSON schema in `output_config.format` or `output_format` on `/v1/messages`,
  which the answer did not follow, is now a 400, as `response_format` is
  ([#137](https://github.com/p4ik/mlx-beam/pull/137))
- Tools that the prompt of a request would leave out are now a 400, and
  `/health.capabilities.tools` is `false` for a model whose chat template takes none
  ([#137](https://github.com/p4ik/mlx-beam/pull/137),
  [#162](https://github.com/p4ik/mlx-beam/pull/162))
- `chat_template`, `truncation`, `bos_token` and every other setting of the
  renderer in `chat_template_kwargs` are now a 400, and in
  `--chat-template-args` they stop the start
  ([#137](https://github.com/p4ik/mlx-beam/pull/137))
- An unknown effort word or thinking switch in `chat_template_kwargs` is now a
  400, and in `--chat-template-args` it stops the start for every model
  ([#137](https://github.com/p4ik/mlx-beam/pull/137))
- A count with a fraction, such as `max_tokens: 1.9`, is now a 400
  ([#137](https://github.com/p4ik/mlx-beam/pull/137))
- The log names each request field that the server ignores, once per run
  ([#137](https://github.com/p4ik/mlx-beam/pull/137))
- A prompt cache larger than `--prompt-cache-disk-bytes` is saved as far as it fits,
  the newest conversations first; before, nothing was written.
  `/health` counts what is left out in `save_skipped_over_cap`
  ([#168](https://github.com/p4ik/mlx-beam/pull/168))
- When memory is short and the prompt cache is empty, running requests give up the
  restore points of recurrent and sliding-window layers and draft heads before a
  prompt waits; `/health.prompt_cache.checkpoints_given_up` counts them
  ([#170](https://github.com/p4ik/mlx-beam/pull/170))
- Images must be PNG, JPEG (up to 100 scans), GIF or WebP; anything else is a 400,
  or a note to the model in a tool result
  ([#177](https://github.com/p4ik/mlx-beam/pull/177),
  [#181](https://github.com/p4ik/mlx-beam/pull/181))
- `/v1/messages/count_tokens` answers 400 when the images alone do not fit in the
  context ([#177](https://github.com/p4ik/mlx-beam/pull/177))
- `mlx-beam-vision` needs Pillow 13 or later, and there are limits for the
  metadata of an image ([#177](https://github.com/p4ik/mlx-beam/pull/177))
- Largest image raised from 32 to 89 megapixels
  ([#177](https://github.com/p4ik/mlx-beam/pull/177))

### Fixed
- Text from a client, such as a tool result, could be read as a control token of the
  model; it now arrives as text, or the request is refused
  ([#192](https://github.com/p4ik/mlx-beam/pull/192))
- The memory of requests that wait has a limit: their images have the tokens of one
  prompt together, and their bodies 1 GiB; `/health.room` shows both
  ([#190](https://github.com/p4ik/mlx-beam/pull/190))
- A tool result cut inside an emoji made every later request of the conversation a
  400; the model now reads U+FFFD in its place
  ([#158](https://github.com/p4ik/mlx-beam/pull/158))
- Gemma 4 ignored an effort word in a request with an image, and an image added to
  a conversation made the server read all of it again
  ([#144](https://github.com/p4ik/mlx-beam/pull/144))
- NemoChonk Nano went on thinking at the level of an effort word when a request
  switched thinking off ([#144](https://github.com/p4ik/mlx-beam/pull/144))
- gpt-oss never saw a system message inside the conversation, and Qwen3.5,
  Qwen3.8 and Mistral refused it ([#141](https://github.com/p4ik/mlx-beam/pull/141))
- gpt-oss never saw the second of two system messages at the start, such as
  `instructions` and a `developer` message on `/v1/responses`, and Qwen3.5
  refused them ([#141](https://github.com/p4ik/mlx-beam/pull/141))
- Mistral and Devstral checkpoints with a `tekken.json` saw photos as the camera
  stores them, often lying on their side
  ([#188](https://github.com/p4ik/mlx-beam/pull/188))
- Transparent parts of an image, also those of a palette or a key color, are white
  for the model; it saw the color stored below them, often black
  ([#188](https://github.com/p4ik/mlx-beam/pull/188))
- PNGs in 16-bit grey, such as some scans, arrived as a white picture
  ([#188](https://github.com/p4ik/mlx-beam/pull/188))
- Muse Glimmer 30B wrote all tools again behind each further system message
  ([#141](https://github.com/p4ik/mlx-beam/pull/141))
- gpt-oss: an answer with reasoning, a note to the user and a tool call was a 400
  when it came back, and the agent could not go on
  ([#148](https://github.com/p4ik/mlx-beam/pull/148))
- `beam serve` could wait half a minute before it listened, on a Mac where nothing
  answers for the name of its own address
  ([#186](https://github.com/p4ik/mlx-beam/pull/186))
- gpt-oss refused its own answer when it came back with `tool_calls: null` or `[]`,
  as `model_dump()` of the OpenAI SDK writes it
  ([#148](https://github.com/p4ik/mlx-beam/pull/148))
- `/v1/responses`: an answer with text and a tool call came back as two turns, and
  its reasoning could be lost or go to another turn
  ([#148](https://github.com/p4ik/mlx-beam/pull/148))
- `/v1/responses` streamed no deltas for the arguments of a tool call, so a client
  written after OpenAI's guide got empty arguments
  ([#149](https://github.com/p4ik/mlx-beam/pull/149))
- `/v1/responses`: the stream helper of OpenAI's SDK for TypeScript ended with an
  error once the model reasoned ([#149](https://github.com/p4ik/mlx-beam/pull/149))
- `/v1/responses` left out `cache_write_tokens`, and a client that checks the answer
  against OpenAI's types refused it
  ([#149](https://github.com/p4ik/mlx-beam/pull/149))
- Gemma 4: text in front of a tool call came back behind the call's result
  ([#148](https://github.com/p4ik/mlx-beam/pull/148))
- Mistral Small 3.2 refused every conversation with reasoning in an earlier turn,
  such as that of another model; the prompt has the turn without it
  ([#148](https://github.com/p4ik/mlx-beam/pull/148))
- Muse Glimmer 30B lost the text beside a tool call when the answer came back, and
  gpt-oss all calls of one answer but the first
  ([#148](https://github.com/p4ik/mlx-beam/pull/148))
- Gemma 4 and Muse: in a tool loop of hundreds of turns, each request spent
  seconds on writing its prompt
  ([#148](https://github.com/p4ik/mlx-beam/pull/148))
- A stop string in the reasoning ended the request without an answer, for Gemma 4
  `"\n"` every time, and one in the arguments of a tool call cut the call
  ([#167](https://github.com/p4ik/mlx-beam/pull/167))
- `/v1/messages` could name another stop sequence than the one that ended the
  answer ([#167](https://github.com/p4ik/mlx-beam/pull/167))
- `/v1/completions` missed a stop string that begins inside a marker, and dropped
  the space that the text starts with, behind a prompt that ends in text
  ([#167](https://github.com/p4ik/mlx-beam/pull/167))
- An answer about `<think>` or `</think>` lost the markers, and the rest of it
  became reasoning ([#167](https://github.com/p4ik/mlx-beam/pull/167))
- gpt-oss and Muse: when the model left out the end of its reasoning, the answer
  was reasoning too and the client got none
  ([#167](https://github.com/p4ik/mlx-beam/pull/167))
- gpt-oss: reasoning behind a stray `commentary` channel stood in the answer, and a
  reasoning budget could close a tool call in its arguments
  ([#167](https://github.com/p4ik/mlx-beam/pull/167))
- When `max_tokens` cut the output behind the opener of a tool call, the opener was
  missing, and inside a character the answer ended in `�`
  ([#167](https://github.com/p4ik/mlx-beam/pull/167))
- `enable_thinking: "false"` and `reasoning_effort: "none"` in
  `chat_template_kwargs` or `--chat-template-args` left thinking on
  ([#137](https://github.com/p4ik/mlx-beam/pull/137))
- `/v1/messages` and `/v1/responses` ignored `chat_template_kwargs`, and
  `/v1/messages` ignored `output_config.effort` and `thinking.display: omitted`
  ([#137](https://github.com/p4ik/mlx-beam/pull/137))
- `/v1/messages` read a text of `null` as the word None
  ([#137](https://github.com/p4ik/mlx-beam/pull/137))
- `/v1/messages` gave the input tokens of a stream only at its start, so LangChain for
  Python, which reads the counts at the end, showed 0
  ([#152](https://github.com/p4ik/mlx-beam/pull/152))
- Clients such as Claude Code gave a stream up during a long prompt, queue wait or
  tool call, because the server sent nothing that they count as an event
  ([#146](https://github.com/p4ik/mlx-beam/pull/146))
- A stream held finished text back while the next token could begin a stop string or
  a tool call ([#146](https://github.com/p4ik/mlx-beam/pull/146))
- A penalty window longer than the context, such as
  `presence_context_size: 4294967296`, counts as the whole text, and `true` among
  the token ids of `prompt` is a 400
  ([#136](https://github.com/p4ik/mlx-beam/pull/136))
- Baichuan-M1, Phixtral, PLaMo 2 and 3 and Youtu-LLM: token ids outside the
  vocabulary were not refused ([#136](https://github.com/p4ik/mlx-beam/pull/136))
- With about 1000 files and connections open, requests without streaming got a
  500 ([#136](https://github.com/p4ik/mlx-beam/pull/136))
- Some wrong values, such as half of an emoji in a stop string, gave a 500
  instead of a 400, and errors repeated a long value in full
  ([#136](https://github.com/p4ik/mlx-beam/pull/136))
- With a stop string or a refused tool call, the log probabilities could miss
  tokens of the answer or list tokens that are not in it
  ([#102](https://github.com/p4ik/mlx-beam/pull/102))
- GLM, Muse, MiniMax, LongCat and MiniCPM: a text in a tool call could lose the
  spaces and line breaks at its ends, or all behind the format's end tag
  ([#129](https://github.com/p4ik/mlx-beam/pull/129))
- A tool call that was refused could be missing from the answer or stand behind
  the text that followed it ([#102](https://github.com/p4ik/mlx-beam/pull/102))
- gpt-oss and Muse: a tool call that could not go out as one was missing from
  the answer or stood there changed
  ([#103](https://github.com/p4ik/mlx-beam/pull/103))
- Kimi K2 can give two calls of one answer the same `id`, and a tool result names its
  call by it; the second now gets another number
  ([#161](https://github.com/p4ik/mlx-beam/pull/161))
- gpt-oss: a tool call with the text `<|call|>` in its arguments went out cut
  ([#103](https://github.com/p4ik/mlx-beam/pull/103))
- A prompt could take more memory than was free where a call was narrower, or its
  context much longer, than those before, on models such as GLM-4.7-Flash
  ([#179](https://github.com/p4ik/mlx-beam/pull/179))
- A call of a long prompt could take more memory than was free when the buffers of
  the KV cache grew in it, most of all a narrow one
  ([#191](https://github.com/p4ik/mlx-beam/pull/191))
- Models with a sliding window, such as Gemma 4, kept all tokens of the last prefill
  call in memory and in the prompt cache, not the window alone
  ([#179](https://github.com/p4ik/mlx-beam/pull/179))
- `--prefill-slice` above 2048 read 2048 tokens at once unless
  `--prefill-step-size` was raised too
  ([#179](https://github.com/p4ik/mlx-beam/pull/179))
- Flint and Muse Spark read memory behind the last expert where the numbers in front
  of the experts were broken (NaN), and Muse Spark hid it
  ([#163](https://github.com/p4ik/mlx-beam/pull/163))
- A tool parameter with the schema `true` ended a request with a 500 when the
  model called the tool, as did a LongCat call without arguments
  ([#129](https://github.com/p4ik/mlx-beam/pull/129))
- gpt-oss refused a tool without a `description`, and Muse Glimmer 30B one without a
  `description` or `parameters` ([#149](https://github.com/p4ik/mlx-beam/pull/149))
- gpt-oss gave its reasoning as the answer with thinking off or without room for
  it; such a request is now a 400. Send `reasoning_effort: low` or raise
  `max_tokens`. ([#104](https://github.com/p4ik/mlx-beam/pull/104))
- Gemma 4 26B-A4B and 31B read images with a wrong attention mask, and the
  answers about them could be wrong
  ([#111](https://github.com/p4ik/mlx-beam/pull/111))
- Falcon-H1, Granite 4, Mamba-2, Nemotron-H, PLaMo-2 and RWKV-7 checkpoints with
  a state size that 32 does not divide, such as tiny test models, gave wrong
  answers ([#124](https://github.com/p4ik/mlx-beam/pull/124))
- Muse went on with its reasoning in the answer, or wrote a tool call there as
  text, once the reasoning budget was spent. Give requests with tools a larger
  budget.
  ([#112](https://github.com/p4ik/mlx-beam/pull/112))
- Muse and Qwen3-Coder: a number for a tool parameter that takes numbers and fixed
  texts, such as `int | "auto"`, reached the client as text
  ([#129](https://github.com/p4ik/mlx-beam/pull/129))
- gpt-oss and Muse: when `max_tokens` cut the output right behind a spent
  reasoning budget, a marker such as `<|start|>` could be the answer
  ([#112](https://github.com/p4ik/mlx-beam/pull/112))
- gpt-oss and Muse: when `max_tokens` cut the output in the head of the next
  message, the answer ended in `<|start|>` or ` to`
  ([#123](https://github.com/p4ik/mlx-beam/pull/123))
- Muse: a note to the user before or between tool calls stood in the answer with
  its markers ([#123](https://github.com/p4ik/mlx-beam/pull/123))
- Qwen3.5, Qwen3.8 and other models with the same call format: large integers in
  a tool call lost digits, and `null` and wrong booleans went out changed
  ([#113](https://github.com/p4ik/mlx-beam/pull/113))
- A text for a tool parameter that is optional or a `$ref` could reach the client
  as a number, a boolean or an object, for GLM and Muse among others
  ([#129](https://github.com/p4ik/mlx-beam/pull/129))
- gpt-oss: a tool call with a small JSON error came back as text, where other
  models' calls are mended ([#114](https://github.com/p4ik/mlx-beam/pull/114))
- Gemma 4, gpt-oss and Mistral: a tool call came back as text when a tool or a
  parameter had a name such as `-n`, `fs:read` or `my file`
  ([#134](https://github.com/p4ik/mlx-beam/pull/134))
- gpt-oss: a tool call cut off before its arguments went out as a call without
  arguments ([#114](https://github.com/p4ik/mlx-beam/pull/114))
- `/metrics`: the counters fell to 0 when the engine ended, and several tool calls
  that the model wrote in one block counted as one
  ([#143](https://github.com/p4ik/mlx-beam/pull/143))
- `/health` and `/metrics` counted a tool call whose arguments are written as a JSON
  text, as Granite does, as `coerced`
  ([#143](https://github.com/p4ik/mlx-beam/pull/143))
- Phi-3-small with a smaller vocabulary than the released checkpoints have could
  lose logits or fail to start
  ([#125](https://github.com/p4ik/mlx-beam/pull/125))
- With speculative decoding and several requests at once, the shared KV cache grew
  longer than the longest of them
  ([#115](https://github.com/p4ik/mlx-beam/pull/115))
- GLM: of several tool calls in one JSON list only the first reached the client
  ([#129](https://github.com/p4ik/mlx-beam/pull/129))
- gpt-oss and Muse: once the reasoning budget was spent, the model could not call
  a tool and guessed instead
  ([#182](https://github.com/p4ik/mlx-beam/pull/182))
- Gemma 4 and Muse: once the reasoning budget was spent, the rest of the answer
  was written without speculative decoding
  ([#116](https://github.com/p4ik/mlx-beam/pull/116))
- Qwen: a tool parameter with a blank in its name reached the client under the
  first word of it ([#134](https://github.com/p4ik/mlx-beam/pull/134))
- A conversation too large for `--prompt-cache-bytes` pushed every other one out
  of the prompt cache and was not stored itself
  ([#117](https://github.com/p4ik/mlx-beam/pull/117))
- The first new chat after a long conversation could stop all other answers for
  seconds, up to 16 after 128,000 tokens
  ([#126](https://github.com/p4ik/mlx-beam/pull/126))
- `--prompt-cache-size 1` kept the system prompt and never a conversation
  ([#126](https://github.com/p4ik/mlx-beam/pull/126))
- MiMo-V2.6-Distill-Qwen-9B: tool calls came back as text
  ([#134](https://github.com/p4ik/mlx-beam/pull/134))
- `--decode-concurrency` below `--prompt-concurrency` was raised without a word,
  and more rows than set could decode. Set `--prompt-concurrency` no higher than
  `--decode-concurrency`, or the server does not start.
  ([#118](https://github.com/p4ik/mlx-beam/pull/118))
- A long answer held several old copies of its growing KV cache in memory, most
  of all with speculative decoding or when other answers ended beside it
  ([#120](https://github.com/p4ik/mlx-beam/pull/120))
- Speculative decoding went on where plain decoding was faster, and a short run
  of refused drafts could pause it for long
  ([#121](https://github.com/p4ik/mlx-beam/pull/121),
  [#159](https://github.com/p4ik/mlx-beam/pull/159))
- Models with a linear layer in place of attention in some blocks, such as Llama
  3.1 Nemotron 51B, did not start
  ([#132](https://github.com/p4ik/mlx-beam/pull/132))
- `--kv-config` with a model that has blocks without a cache, such as Nemotron-H,
  gave the bits to another layer than the profile names, or to none
  ([#157](https://github.com/p4ik/mlx-beam/pull/157))
- `plain_steps` in `/health` and `/metrics` counted one step too many whenever
  requests started to decode
  ([#143](https://github.com/p4ik/mlx-beam/pull/143))
- `--host` with an IPv6 address, such as `::1`, failed once the model was loaded
  ([#131](https://github.com/p4ik/mlx-beam/pull/131))
- An end token 0 in the model's `generation_config.json` was ignored, and an answer
  could run on past its end ([#138](https://github.com/p4ik/mlx-beam/pull/138))
- Without an answer from the Hub, a start waited 23 s or more for a missing file and
  did not name it; image parts and unrequested draft heads are optional
  ([#135](https://github.com/p4ik/mlx-beam/pull/135),
  [#156](https://github.com/p4ik/mlx-beam/pull/156))
- A vision package that does not load was reported as one that is not installed;
  `/health.vision` and the error for an image give the reason
  ([#131](https://github.com/p4ik/mlx-beam/pull/131))
- With little memory free, a prompt was refused and the prompt cache emptied
  although the memory was there, in buffers MLX keeps for later
  ([#140](https://github.com/p4ik/mlx-beam/pull/140))
- A long prompt beside a stream of short ones could be refused as too large for
  memory
  ([#140](https://github.com/p4ik/mlx-beam/pull/140))
- While a prompt waited for memory, every answer beside it slowed down to fewer
  than 20 steps per second
  ([#142](https://github.com/p4ik/mlx-beam/pull/142))
- Prompts read at the same time could all be refused as too large for memory,
  although there was room for each of them alone
  ([#140](https://github.com/p4ik/mlx-beam/pull/140))
- The KV cache of the last answer stayed in memory until the next request, also
  where the prompt cache did not keep it
  ([#140](https://github.com/p4ik/mlx-beam/pull/140))
- With Falcon-H1 and Baichuan-M1, a stored answer also held the recurrent state of
  the rows beside it, which `--prompt-cache-bytes` did not count
  ([#153](https://github.com/p4ik/mlx-beam/pull/153))
- Requests that waited for a slot did not use what the prompt cache got in the
  meantime: 24 with one system prompt read it 24 times
  ([#150](https://github.com/p4ik/mlx-beam/pull/150))
- With reasoning models, every turn of a conversation stayed in the prompt cache as
  its own copy: a long chat took much more memory and pushed other conversations out
  ([#155](https://github.com/p4ik/mlx-beam/pull/155))
- `--prompt-cache-bytes` dropped conversations too early, and `/health` named too many
  bytes: what several entries of the prompt cache share was counted in each
  ([#168](https://github.com/p4ik/mlx-beam/pull/168))
- A stop that had no time left to save the prompt cache emptied its folder; the
  entries of the last start now stay
  ([#168](https://github.com/p4ik/mlx-beam/pull/168))
- The images of a request are decoded one at a time, and only when the request
  fits in the context
  ([#177](https://github.com/p4ik/mlx-beam/pull/177))

**Full Changelog**: [v0.1.0a13...v0.1.0a14](https://github.com/p4ik/mlx-beam/compare/v0.1.0a13...v0.1.0a14)

## [0.1.0a13] - 2026-12-19

### Added
- Support for Qwen4 MoE checkpoints, such as Qwen4-35B-A3B: text, thinking, tool
  calls and images ([#55](https://github.com/p4ik/mlx-beam/pull/55),
  [#57](https://github.com/p4ik/mlx-beam/pull/57),
  [#60](https://github.com/p4ik/mlx-beam/pull/60))
- Speculative decoding for Qwen4 with its own draft head,
  `--draft-model bundled` ([#61](https://github.com/p4ik/mlx-beam/pull/61))
- `--stream-ngram-table` flag to keep Qwen4's n-gram table on disk instead of in
  memory: 12.8 of the 35.2 GB of the 4-bit conversion
  ([#56](https://github.com/p4ik/mlx-beam/pull/56))
- `--lookup` flag for speculative decoding without a draft head: it proposes
  text that already occurred in the request
  ([#59](https://github.com/p4ik/mlx-beam/pull/59))
- Speculative decoding for all requests in a batch, not only for a request that
  runs alone ([#51](https://github.com/p4ik/mlx-beam/pull/51))
- `--prompt-cache-dir` flag to keep the prompt cache across a restart
  ([#45](https://github.com/p4ik/mlx-beam/pull/45),
  [#92](https://github.com/p4ik/mlx-beam/pull/92))
- Support for more text models: `bailing_hybrid`, `flint`, `minimax_m3_vl`,
  `mistral4`, `muse_spark`, `olmo_hybrid`, `qwen4_exp`, `spark2_5`
  ([#47](https://github.com/p4ik/mlx-beam/pull/47))
- `/health` fields for the version of the image code, and for whether requests
  with images use speculative decoding
  ([#52](https://github.com/p4ik/mlx-beam/pull/52),
  [#57](https://github.com/p4ik/mlx-beam/pull/57))

### Changed
- Minimum mlx version raised from 0.32 to 0.32.4
  ([#52](https://github.com/p4ik/mlx-beam/pull/52))
- `/health.speculative`: fields under `regulator` are maps by batch width, not
  single values ([#51](https://github.com/p4ik/mlx-beam/pull/51),
  [#59](https://github.com/p4ik/mlx-beam/pull/59))
- `--exact-verify` defaults to `auto` instead of `off`, and no longer takes
  `positions` ([#79](https://github.com/p4ik/mlx-beam/pull/79))
- `--exact-verify kernels` stops the start for a model it does not support,
  instead of falling back. Use `auto` for such a model.
  ([#79](https://github.com/p4ik/mlx-beam/pull/79))
- Answers can differ slightly on Qwen3.5 and Qwen3-Next, on images with the
  Qwen3-VL tower, and with top-p
  ([#47](https://github.com/p4ik/mlx-beam/pull/47),
  [#52](https://github.com/p4ik/mlx-beam/pull/52))
- Reasoning in `[THINK]` blocks, or in `<think>` blocks written as plain text,
  goes to the reasoning field if the chat template controls them. Where thinking
  cannot be switched off, a request with thinking off is now a 400.
  ([#47](https://github.com/p4ik/mlx-beam/pull/47))
- Tool calls in the `pythonic` and `minicpm5` formats are recognized when the
  checkpoint names no tool parser
  ([#47](https://github.com/p4ik/mlx-beam/pull/47))
- Mistral 3 checkpoints that name no context length get 131072 instead of an
  unknown one ([#47](https://github.com/p4ik/mlx-beam/pull/47))
- A `null` in `chat_template_kwargs` is treated like a field that was not sent
  ([#66](https://github.com/p4ik/mlx-beam/pull/66))

### Fixed
- Gemma 4 12B did not see images
  ([#49](https://github.com/p4ik/mlx-beam/pull/49))
- Muse Glimmer misread images that are not square
  ([#52](https://github.com/p4ik/mlx-beam/pull/52))
- Qwen3-VL towers with a quantized position table misread images
  ([#52](https://github.com/p4ik/mlx-beam/pull/52))
- The error for a refused image asked to install the `vision` extra, even when
  it was installed ([#57](https://github.com/p4ik/mlx-beam/pull/57))
- Several tool calls in one pythonic list were read as a single call
  ([#47](https://github.com/p4ik/mlx-beam/pull/47))
- MiniMax tool calls could contain `null` instead of the real value
  ([#47](https://github.com/p4ik/mlx-beam/pull/47))
- Tool calls with `NaN` or an infinity in their arguments gave invalid JSON
  ([#60](https://github.com/p4ik/mlx-beam/pull/60))
- The reasoning budget could cut off a tool call that the model made while it
  was thinking ([#50](https://github.com/p4ik/mlx-beam/pull/50))
- Muse checkpoints that name the parser `muse_spark` did not load
  ([#47](https://github.com/p4ik/mlx-beam/pull/47))
- DeepSeek V3.2 refused conversations with a past tool call
  ([#47](https://github.com/p4ik/mlx-beam/pull/47))
- `--reasoning-field none`: think markers and parts of tool calls showed in the
  answer or went missing ([#75](https://github.com/p4ik/mlx-beam/pull/75),
  [#94](https://github.com/p4ik/mlx-beam/pull/94))
- Muse gave its reasoning as the answer when the token limits left no room for
  thinking; such a request is now a 400. Raise `max_tokens` or
  `max_reasoning_tokens`. ([#53](https://github.com/p4ik/mlx-beam/pull/53))
- gpt-oss and Muse could show reasoning as the answer, or the answer as
  reasoning ([#50](https://github.com/p4ik/mlx-beam/pull/50))
- Characters could get lost or garbled where the reasoning budget ended the
  thinking ([#78](https://github.com/p4ik/mlx-beam/pull/78),
  [#97](https://github.com/p4ik/mlx-beam/pull/97))
- `enable_thinking` sent as `"no"`, `"off"` or `"0"` switched thinking on; an
  unknown value is now a 400 ([#66](https://github.com/p4ik/mlx-beam/pull/66),
  [#83](https://github.com/p4ik/mlx-beam/pull/83))
- `/v1/responses` still applied the effort settings of the server with thinking
  off ([#55](https://github.com/p4ik/mlx-beam/pull/55))
- Stop strings could leave a part of themselves in the answer
  ([#60](https://github.com/p4ik/mlx-beam/pull/60),
  [#94](https://github.com/p4ik/mlx-beam/pull/94))
- Log probabilities were missing for some tokens before a stop string, and for
  text at the start of a gpt-oss or Muse message
  ([#65](https://github.com/p4ik/mlx-beam/pull/65),
  [#76](https://github.com/p4ik/mlx-beam/pull/76),
  [#87](https://github.com/p4ik/mlx-beam/pull/87))
- Requests could wait forever while others kept being served from the prompt
  cache, and with `--kv-bits` the server could crash under load
  ([#54](https://github.com/p4ik/mlx-beam/pull/54))
- A cached system prompt of DeepSeek V3.2 kept the memory of the whole
  conversation ([#55](https://github.com/p4ik/mlx-beam/pull/55))
- Speculative decoding often gave the same text for equal requests without a
  `seed` ([#71](https://github.com/p4ik/mlx-beam/pull/71))
- The draft head did not see all of a long new prompt after a prompt cache hit
  ([#73](https://github.com/p4ik/mlx-beam/pull/73),
  [#91](https://github.com/p4ik/mlx-beam/pull/91))
- `/health.speculative` gave a too high `acceptance`
  ([#51](https://github.com/p4ik/mlx-beam/pull/51))
- `--exact-verify kernels` had no effect on models with 4- or 5-bit layers
  ([#52](https://github.com/p4ik/mlx-beam/pull/52))
- `--kv-bits` did nothing on models that cannot use it; it now stops the start
  ([#55](https://github.com/p4ik/mlx-beam/pull/55))
- A start from a Hugging Face repository could mix files from two of its
  versions ([#56](https://github.com/p4ik/mlx-beam/pull/56),
  [#58](https://github.com/p4ik/mlx-beam/pull/58))
- A start that timed out kept running in the background
  ([#96](https://github.com/p4ik/mlx-beam/pull/96))

**Full Changelog**: [v0.1.0a12...v0.1.0a13](https://github.com/p4ik/mlx-beam/compare/v0.1.0a12...v0.1.0a13)

## [0.1.0a12] - 2026-11-05

### Changed
- `/v1/messages` refuses a text, image or thinking block before a `tool_result`
  with a 400. Put the tool results first.
  ([#37](https://github.com/p4ik/mlx-beam/pull/37))
- Minimum mistral-common version raised from 1.8.4 to 1.11.7
  ([#43](https://github.com/p4ik/mlx-beam/pull/43))

### Fixed
- Gemma 4 with a reasoning budget of 0 showed `thought` and channel markers in
  the answer ([#39](https://github.com/p4ik/mlx-beam/pull/39))
- Muse took ` to=self` inside an answer for reasoning, and made no tool calls
  when `max_tokens` left no room for reasoning
  ([#40](https://github.com/p4ik/mlx-beam/pull/40))
- Thinking that a request switched on stayed off when the server ran with
  `--max-reasoning-tokens 0` ([#41](https://github.com/p4ik/mlx-beam/pull/41))
- `/v1/responses`: an effort level did not switch thinking on when the server
  had it off ([#42](https://github.com/p4ik/mlx-beam/pull/42))
- `/v1/responses`: a stream with an error did not end with `response.failed`,
  which the OpenAI SDK waits for
  ([#42](https://github.com/p4ik/mlx-beam/pull/42))
- Qwen3-VL-MoE checkpoints without a processor file had no image input
  ([#38](https://github.com/p4ik/mlx-beam/pull/38))

**Full Changelog**: [v0.1.0a11...v0.1.0a12](https://github.com/p4ik/mlx-beam/compare/v0.1.0a11...v0.1.0a12)

## [0.1.0a11] - 2026-10-11

### Fixed
- Any web page could start generation on a server without an API key; origins
  that are not on `--allowed-origins` now get a 403. Add the origins of browser
  extensions and Electron apps to the list.
  ([#28](https://github.com/p4ik/mlx-beam/pull/28))
- Image requests failed on Mistral checkpoints with a Pixtral vision tower
  ([#23](https://github.com/p4ik/mlx-beam/pull/23))
- Official Mistral checkpoints garbled text beyond ASCII and failed at the
  second step of a tool loop ([#24](https://github.com/p4ik/mlx-beam/pull/24))
- Gemma 4 12B: an image prompt in a batch could give wrong answers, also for
  the prompts beside it ([#25](https://github.com/p4ik/mlx-beam/pull/25))
- Prompts that waited for memory could be refused with a 400 as soon as the
  other requests ended ([#25](https://github.com/p4ik/mlx-beam/pull/25))
- Models with a sliding window, such as Gemma 4, gpt-oss and Muse, could answer
  differently in a batch than alone
  ([#29](https://github.com/p4ik/mlx-beam/pull/29))
- Hybrid models, such as Qwen3.5, processed the whole conversation again after
  an image ([#27](https://github.com/p4ik/mlx-beam/pull/27))
- Checkpoints without `preprocessor_config.json` had no image input with
  transformers 5.19 ([#30](https://github.com/p4ik/mlx-beam/pull/30))
- Some checkpoints of Gemma 4 12B, Muse Glimmer and Mistral Small 3.2 had no
  image input ([#31](https://github.com/p4ik/mlx-beam/pull/31))
- An engine error during an image request came back as a 400 without a log
  entry; it is now a 500 ([#26](https://github.com/p4ik/mlx-beam/pull/26))

**Full Changelog**: [v0.1.0a10...v0.1.0a11](https://github.com/p4ik/mlx-beam/compare/v0.1.0a10...v0.1.0a11)

## [0.1.0a10] - 2026-10-04

### Added
- Support for official Mistral checkpoints, which ship `tekken.json` instead of
  a chat template: text, tool calls and images
  ([#15](https://github.com/p4ik/mlx-beam/pull/15))
- Image input for Gemma 4 12B
  ([#16](https://github.com/p4ik/mlx-beam/pull/16))

### Fixed
- Checkpoints with a quantized vision tower, such as Granite Vision in 8 bit,
  had no image input ([#14](https://github.com/p4ik/mlx-beam/pull/14))
- Checkpoints without `preprocessor_config.json`, such as many from
  `mlx-community`, had no image input
  ([#14](https://github.com/p4ik/mlx-beam/pull/14))

**Full Changelog**: [v0.1.0a9...v0.1.0a10](https://github.com/p4ik/mlx-beam/compare/v0.1.0a9...v0.1.0a10)

## [0.1.0a9] - 2026-10-04

### Fixed
- A forged CORS preflight request could write its own headers into the response
  ([#8](https://github.com/p4ik/mlx-beam/pull/8))
- Muse with thinking off showed its reasoning as the answer and made no tool
  calls; such a request is now a 400. Use `reasoning_effort: low` instead.
  ([#8](https://github.com/p4ik/mlx-beam/pull/8))
- Hybrid models with thinking off processed the whole conversation again on
  every second turn ([#8](https://github.com/p4ik/mlx-beam/pull/8))

**Full Changelog**: [v0.1.0a8...v0.1.0a9](https://github.com/p4ik/mlx-beam/compare/v0.1.0a8...v0.1.0a9)

## [0.1.0a8] - 2026-09-26

### Fixed
- Qwen3-VL, Qwen3.5 and Qwen3.8 checkpoints did not load

**Full Changelog**: [v0.1.0a7...v0.1.0a8](https://github.com/p4ik/mlx-beam/compare/v0.1.0a7...v0.1.0a8)

## [0.1.0a7] - 2026-09-26

### Added
- `--api-key` flag to protect the server with a key, and `--allowed-hosts` flag
  to protect it against DNS rebinding

### Changed
- A server that other machines can reach starts only with `--api-key`. Use
  `--skip-api-key` to run it without a key.
- Web pages can no longer read answers by default. Name the allowed ones in
  `--allowed-origins`.
- Python 3.12 or later is required (was 3.11)
- A message with a role other than `system`, `developer`, `user`, `assistant` or
  `tool` is refused with a 400
- `/v1/responses` refuses `background: true` with a 400 instead of ignoring it
- `developer` messages keep their role where the chat template knows it, such as
  gpt-oss

### Fixed
- Qwen3-VL, Qwen3.5 and Qwen3.8 misread images
- Muse showed its reasoning in the answer
- gpt-oss and Muse could not call tools with thinking off
- gpt-oss: a reasoning budget of 0 also blocked the answer and tool calls, and
  small budgets were exceeded
- Tool calls with their arguments as JSON text, as Granite writes them, were
  refused
- Granite checkpoints with quantized weights from mlx-vlm did not load
- Images inside tool results did not reach the model
- Text next to a think block or a tool call could get lost or end up in the
  wrong field
- `logprobs` also listed tokens of the reasoning
- A very small `top_p` could remove every candidate and give a wrong token

**Full Changelog**: [v0.1.0a6...v0.1.0a7](https://github.com/p4ik/mlx-beam/compare/v0.1.0a6...v0.1.0a7)

## [0.1.0a6] - 2026-09-25

### Fixed
- A clean install of `mlx-beam[vision]` refused every image because torch and
  torchvision were missing

**Full Changelog**: [v0.1.0a5...v0.1.0a6](https://github.com/p4ik/mlx-beam/compare/v0.1.0a5...v0.1.0a6)

## [0.1.0a5] - 2026-09-25

### Added
- Image input with `mlx-beam[vision]` for Qwen3-VL, Qwen3.5, Qwen3.8, Mistral 3,
  Gemma 4 E-series, Muse Glimmer and Granite Vision 4.1
- Anthropic's Messages API: `/v1/messages` and `/v1/messages/count_tokens`
- Support for the reasoning and tool calls of gpt-oss and Muse
- Speculative decoding for requests with sampling, and for GLM-4.7 with its own
  draft head
- Automatic draft depth for speculative decoding, with a pause when the drafts
  do not pay off
- `--exact-verify` flag for speculative decoding: `positions` gives exactly the
  tokens of plain decoding, `kernels` does it faster where the machine allows it
- Repair of tool calls with common JSON errors, and a check against the schema
  of the tool
- Memory protection: prompts that do not fit run in smaller steps, wait or get a
  400, instead of ending the server
- `/metrics` endpoint in the Prometheus format
- `/v1/models` fields for the context length, input types and effort levels of
  the model
- Support for checkpoints in the B.E.A.M. package layout, which bring their own
  draft head and KV cache settings

### Changed
- `reasoning_effort` follows the levels that the chat template accepts, and
  switches thinking on where the server has it off
- The same `seed` gives other tokens than in 0.1.0a4
- `--prompt-cache-bytes` limits only the stored prompts, not the caches of
  running requests

### Fixed
- `--kv-bits` on a model that cannot use it, such as gpt-oss, ended the server
  at the first request; it now stops the start
- `--kv-bits` and `--kv-group-size` did not override the KV settings of the
  checkpoint
- An error in the sampler, the draft head or the prompt cache of one request
  could end the server
- Models with a sliding window did not reuse long system prompts, and
  speculative decoding could end the server
- The reasoning budget could be exceeded while another prompt was processed
- A request without streaming went on after the client had left
- A `<think>` inside a user message was taken for the start of the reasoning
- Stop strings of several tokens could leave their start in the answer
- `logprobs` missed tokens of characters such as emoji
- `--draft-model bundled` with a Hugging Face repository did not download the
  draft head of a package

**Full Changelog**: [v0.1.0a4...v0.1.0a5](https://github.com/p4ik/mlx-beam/compare/v0.1.0a4...v0.1.0a5)

## [0.1.0a4] - 2026-09-25

### Added
- Speculative decoding with the draft head that a checkpoint ships,
  `--draft-model bundled`, for a single request without sampling

**Full Changelog**: [v0.1.0a3...v0.1.0a4](https://github.com/p4ik/mlx-beam/compare/v0.1.0a3...v0.1.0a4)

## [0.1.0a3] - 2026-09-19

### Added
- `/health` fields for the memory that Metal uses, and `POST /health/reset-peak`
  to reset its peak

### Changed
- The KV cache is quantized only after the prompt is processed, which is more
  accurate but needs more memory. Use `--kv-prefill quantized` for the old way.

### Fixed
- Gemma 4 could show its reasoning in the answer after a tool call

**Full Changelog**: [v0.1.0a2...v0.1.0a3](https://github.com/p4ik/mlx-beam/compare/v0.1.0a2...v0.1.0a3)

## [0.1.0a2] - 2026-09-18

### Added
- Support in `--kv-config` for the list of layers that a quantized checkpoint
  ships

### Fixed
- Hybrid models processed a repeated prompt from the start instead of taking it
  from the prompt cache
- Each turn of a conversation took its own entry in the prompt cache
- The context length of multimodal checkpoints, such as Qwen3.5, was not
  recognized

**Full Changelog**: [v0.1.0a1...v0.1.0a2](https://github.com/p4ik/mlx-beam/compare/v0.1.0a1...v0.1.0a2)

## [0.1.0a1] - 2026-09-18

The first release.

### Added
- OpenAI-compatible server, `beam serve`: `/v1/chat/completions`,
  `/v1/completions`, `/v1/responses` and `/v1/models`
- Several requests at the same time, without a long prompt holding up the others
- Prompt cache, also for hybrid models
- Quantized KV cache with `--kv-bits` and `--kv-config`
- Reasoning in a field of its own, `--reasoning-field`
- Reasoning budget with `--max-reasoning-tokens` and `--min-response-tokens`
- Tool calls in the formats of Qwen and Mistral and as JSON
- Sampling with `seed`, XTC and log probabilities, with defaults from the flags
  or the checkpoint
- Limits with `--max-context`, `--max-prompt-tokens` and `--max-queued`
- Own chat templates with `--chat-template`
- `/health` endpoint with the settings in use and the state of the server
- `beam doctor` command to check the installation

**Full Changelog**: [v0.1.0a1](https://github.com/p4ik/mlx-beam/commits/v0.1.0a1)
