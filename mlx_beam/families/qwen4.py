"""Qwen4 MoE."""

from mlx_beam.families.recipe import DecodeBuffer, Family

QWEN4 = Family(
    model_types=("qwen4_moe",),
    prompt_format="qwen4",
    control_slots=276,
    reserved_token="<|reserved_token_{id}|>",
    ngram_table_packages=("qwen4_exp",),
    ngram_table_path="ple.ple_embedding.ngram_embedding",
    # 13.5 ms a step with MLX's 50 and 50, 11.0 with these: the GPU waited 2.7
    # and 0.2 of them. With 4,951 MiB of cache, 200,000 tokens and the most that
    # was measured, 16.6 and 14.5; with four rows and 4,666 MiB, 22.2 and 19.6
    # (35B-A3B at 4 bit, 2026-12-24, M5 Ultra).
    decode_buffer=DecodeBuffer(operations=200, elements=200, kv_bytes=4951 << 20),
)
