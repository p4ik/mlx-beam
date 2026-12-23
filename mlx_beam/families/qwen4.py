"""Qwen4 MoE."""

from mlx_beam.families.recipe import Family

QWEN4 = Family(
    name="qwen4",
    model_types=("qwen4_moe",),
    prompt_format="qwen4",
    control_slots=276,
    reserved_token="<|reserved_token_{id}|>",
    ngram_table_packages=("qwen4_exp",),
    ngram_table_path="ple.ple_embedding.ngram_embedding",
)
