"""GLM-4.7-Flash."""

from mlx_beam.families.recipe import DecodeBuffer, Family

GLM4_MOE_LITE = Family(
    model_types=("glm4_moe_lite",),
    # 12.2 ms a step with MLX's 50 and 50, 10.0 with these: the GPU waited 1.9
    # and 0.1 of them. Four rows with 1,706 MiB of cache, the most that is taken,
    # 41.7 and 41.5; with 3,358 MiB 73.2 and 73.7 (8 bit, 2026-12-24, M5 Ultra).
    decode_buffer=DecodeBuffer(operations=200, elements=200, kv_bytes=1706 << 20),
)
