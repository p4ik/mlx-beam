"""The Qwen4 tokenizer, native.

The family ships its tokenizer as Python inside the checkpoint. This
package reads the vocabulary from the checkpoint's files and encodes a
conversation itself, so that code is never run.
"""
