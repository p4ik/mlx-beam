# Qwen4 reference outputs

`reference.json` holds what the family's own code gives for a set of inputs:
the chat encoder `encoding_qwen4.py` of `Qwen/Qwen4-35B-A3B` (Apache-2.0),
run on `tiktoken` with the checkpoint's `tiktoken.model` and
`tokenizer_config.json`. The tests compare the native tokenizer with it; the
checkpoint's code is not part of this repository and is never run by a test.

`source` names the files by SHA-256 and the `tiktoken` version. To make the
file again, run the reference encoder on the inputs stored in it (`messages`,
`tools` and `kwargs` of each chat case, the texts, the id lists) and write its
outputs in the form below.

| Key | Content |
|---|---|
| `texts` | Every distinct segment of the chat cases: `[text, allow_special, ids]`. `allow_special` true means scaffold (control tokens are read), false means data. |
| `tags` | The reference's name for where a segment comes from. |
| `chat` | A conversation with its keywords, and either `segments` (pairs of an index into `texts` and one into `tags`) or the `error` the reference raises (`type`, `message`). A case's ids are the ids of its segments, joined. |
| `plain` | A text with its ids as data (`data`) and with control tokens read (`special`, left out where it equals `data`). The cases named `token/...` have `special` only. |
| `decode` | Ids with their text and each id's bytes (hex). |
| `parse` | Model output as parts (`s` scaffold text, `d` data text, `id` one id) with its `ids` and the `result` of the reference's response parser. |

The vocabulary is not here. The tests that compare ids run where
`MLX_BEAM_QWEN4_CHECKPOINT` names a checkpoint folder; the others need the
segments and errors only. The texts are test data, some of them German.
