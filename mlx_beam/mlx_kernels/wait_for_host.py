"""A kernel that waits, in work that is already on its way, for words the host has
yet to write into memory that both see.

The words lie in blocks, one for each thread of the kernel: a state, a checksum, the
key of the block and its payload. The host stores the state after all else, and the
kernel reads all else after the state, both as MLX's own fences do
(`mlx/backend/metal/fence.cpp`, `mlx/backend/metal/kernels/fence.metal`). The kernel
takes a block only when the checksum fits what it copied as well."""

from __future__ import annotations

import ctypes
import platform
from collections.abc import Callable, Sequence
from functools import lru_cache

import mlx.core as mx
import numpy as np

# The states of a block.
EXPECTED, THERE, FAILED = 0, 1, 2
# Words before the key.
HEAD = 2
# Where the checksum begins: zeros, which a block has before it is written, fit none.
SEED = 0x5BD1E995
# NumPy gives Python's lock up in a call over more elements than this, and gets it back
# late. In pieces below it, 32 tokens of 16 heads and 336 words beside 3 threads that
# compute took 14 to 19 ms instead of 132 to 141 (2026-12-25, M5 Ultra).
KEEPS_LOCK = 500
# After so many looks the kernel gives up by itself, should the host not end its wait:
# 4.7 s at 237 ns each (2026-12-20, M5 Ultra), longer on a slower GPU.
PATIENCE = 20_000_000
# Memory that the GPU sees while it runs needs Metal 3.2.
FIRST_MACOS = 15

# `__ATOMIC_SEQ_CST` of clang: nobody sees the store before what was written ahead of
# it. NumPy's own stores have no order, for the GPU as for another processor.
_SEQ_CST = 5


def _unordered_store(address: int, value: int, order: int) -> None:
    """Where no kernel waits (`gap`)."""
    ctypes.c_uint32.from_address(address).value = value


def _find_store() -> Callable[[int, int, int], None]:
    try:
        store = ctypes.PyDLL(None)["__atomic_store_4"]
    except AttributeError:
        return _unordered_store
    store.argtypes = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int
    store.restype = None
    return store


_store = _find_store()

_HEADER = """
#pragma METAL internals : enable
#include <metal_atomic>
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
// What is read after it is as new as what was read before it.
inline void see_the_host() {
  metal::atomic_thread_fence(
      metal::mem_flags::mem_device,
      metal::memory_order_seq_cst,
      static_cast<metal::thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__));
}
"""
_SOURCE = """
  const uint t = thread_position_in_grid.x;
  volatile coherent(system) device uint* block =
      (volatile coherent(system) device uint*)blocks + t * (HEAD + KEY + PAYLOAD);
  uint looks = 0, arrived = 0;
  while (arrived == 0 && looks < PATIENCE) {{
    looks++;
    see_the_host();
    const uint state = block[0];
    if (state == EXPECTED) continue;
    if (state == FAILED) break;
    see_the_host();
    uint sum = SEED, at = 0;
    bool is_mine = true;
    for (; at < KEY; at++) {{
      const uint word = block[HEAD + at];
      is_mine = is_mine && word == uint(keys[t * KEY + at]);
      sum += word * (2 * at + 1);
    }}
    {copies}
    if (sum != block[1]) continue;
    if (!is_mine) break;
    arrived = looks;
  }}
  looked[t] = arrived;
"""
_COPY = """
    for (uint i = 0; i < SIZE{p}; i++, at++) {{
      const uint word = block[HEAD + at];
      part{p}[t * SIZE{p} + i] = word;
      sum += word * (2 * at + 1);
    }}"""


def gap() -> str | None:
    """Why no kernel can wait on this machine; None when one can."""
    if not mx.metal.is_available():
        return "there is no Metal device"
    release = platform.mac_ver()[0]
    if int(release.split(".")[0] or 0) < FIRST_MACOS:
        return f"macOS {release} is older than {FIRST_MACOS}"
    if _store is _unordered_store:
        return "the system's library has no __atomic_store_4"
    return None


@lru_cache
def _kernel(parts: int):
    copies = "".join(_COPY.format(p=p) for p in range(parts))
    return mx.fast.metal_kernel(
        name=f"wait_for_host_{parts}",
        input_names=["blocks", "keys"],
        output_names=[*(f"part{p}" for p in range(parts)), "looked"],
        header=_HEADER,
        source=_SOURCE.format(copies=copies),
    )


def new_blocks(count: int, key: int, sizes: Sequence[int]) -> mx.array:
    """`count` blocks that nobody has written yet."""
    return mx.array(np.zeros((count, HEAD + key + sum(sizes)), dtype=np.uint32))


def wait_for(
    blocks: mx.array, keys: mx.array, sizes: Sequence[int], patience: int = PATIENCE
) -> tuple[list[mx.array], mx.array]:
    """(the payload of the blocks as one (blocks, size) uint32 array for each of
    `sizes`, for each block how often the kernel looked for it). 0 looks: the block
    failed, came too late or has another key, and its payload is no value."""
    count, key = keys.shape
    template = {"KEY": key, "PAYLOAD": sum(sizes), "HEAD": HEAD, "PATIENCE": patience}
    template |= {"EXPECTED": EXPECTED, "FAILED": FAILED, "SEED": SEED}
    template |= {f"SIZE{p}": size for p, size in enumerate(sizes)}
    *parts, looked = _kernel(len(sizes))(
        inputs=[blocks, keys],
        template=list(template.items()),
        grid=(count, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[*((count, size) for size in sizes), (count,)],
        output_dtypes=[mx.uint32] * (len(sizes) + 1),
    )
    return parts, looked


def seal(blocks: np.ndarray) -> None:
    """Call it when the keys and the payloads of `blocks` are written."""
    width, pieces = blocks.shape[1], []
    for a in range(HEAD, width, KEEPS_LOCK):
        place = np.arange(a, min(a + KEEPS_LOCK, width), dtype=np.uint32) - HEAD
        pieces.append((slice(a, a + KEEPS_LOCK), 2 * place + 1))
    start, step = blocks.ctypes.data, blocks.strides[0]
    for i, block in enumerate(blocks):
        total = sum(int((block[at] * w).sum(dtype=np.uint32)) for at, w in pieces)
        block[1] = (SEED + total) % (1 << 32)
        _store(start + i * step, THERE, _SEQ_CST)
