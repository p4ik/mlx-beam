# Test fixtures

One folder per model repository on the Hugging Face Hub. The files from a
repository are copied unchanged, so the tests run against the text and the
vocabulary the models were trained with, not a paraphrase. No test
downloads anything.

## `qwen4-35b-a3b/`

| File | Repository | Revision | License | SHA-256 |
|---|---|---|---|---|
| `tiktoken.model` | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | `1818a053e7a73515b84be7661dd628c4db7e375f` | Apache-2.0 | `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315` |
| `tokenizer_config.json` | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | `1818a053e7a73515b84be7661dd628c4db7e375f` | Apache-2.0 | `905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15` |
| `reference.json` | made for these tests, see below | | Apache-2.0, as this repository | |

The repository is a conversion of `Qwen/Qwen4-35B-A3B` (Apache-2.0); the two
vocabulary files are what the native tokenizer reads.

`reference.json` holds what the family's own code gives for a set of
inputs: the chat encoder `encoding_qwen4.py` of `Qwen/Qwen4-35B-A3B`, run on
`tiktoken` with the two vocabulary files above. The tests compare the native
tokenizer with it; the checkpoint's code is not part of this repository and
is never run by a test. `source` names the files by SHA-256 and the
`tiktoken` version. To make the file again, run the reference encoder on the
inputs stored in it (`messages`, `tools` and `kwargs` of each chat case,
the texts, the id lists) and write its outputs in the form below. The texts
are test data, some of them German.

| Key | Content |
|---|---|
| `texts` | Every distinct segment of the chat cases: `[text, allow_special, ids]`. `allow_special` true means scaffold (control tokens are read), false means data. |
| `tags` | The reference's name for where a segment comes from. |
| `chat` | A conversation with its keywords, and either `segments` (pairs of an index into `texts` and one into `tags`) or the `error` the reference raises (`type`, `message`). A case's ids are the ids of its segments, joined. |
| `plain` | A text with its ids as data (`data`) and with control tokens read (`special`, left out where it equals `data`). The cases named `token/...` have `special` only. |
| `decode` | Ids with their text and each id's bytes (hex). |
| `parse` | Model output as parts (`s` scaffold text, `d` data text, `id` one id) with its `ids` and the `result` of the reference's response parser. |

## `gpt-oss-20b/`

| File | Repository | Revision | License | SHA-256 |
|---|---|---|---|---|
| `chat_template.jinja` | `openai/gpt-oss-20b` | `6cee5e81ee83917806bbde320786a8fb61efebee` | Apache-2.0 | `a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146` |

## `muse-glimmer-30b/`

| File | Repository | Revision | License | SHA-256 |
|---|---|---|---|---|
| `chat_template.jinja` | `meta-models/Muse-Glimmer-30B` | `a4e59da52a7bc87ae7251dd5545c0dd437c44b68` | Apache-2.0 | `cfc67e5f349f37690dfd31ed1f18bc4442a9dd32fe39a648f993cb4eb3cae678` |
