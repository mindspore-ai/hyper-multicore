# Engram

HyperMulticore provides native Ascend operators for the Engram signed-root gate and helpers for sparse Host-table lookup metadata. The implementation supports forward and backward execution without depending on a downstream training framework.

## Native gate

Build and activate a matching native payload as described in the [build guide](build.md), then call the autograd interface:

```python
from hyper_multicore.torch.ops import hyper_mega_engram_fused

output = hyper_mega_engram_fused(hidden, key_value, weight)
```

The input contract is:

- `hidden`: NPU BF16 or FP16 tensor with shape `[B, S, C, H]`, where `H <= 8192`.
- `key_value`: tensor with shape `[B, S, (C + 1) * H]`; its first `C * H` columns contain keys and the remaining `H` columns contain values.
- `weight`: `[C, H]` query/key scale. The implementation evaluates the fused weight in FP32.
- `eps` and `clamp_value`: positive floating-point stability parameters, both defaulting to `1e-6`.

The output has the same shape and dtype as `hidden`. Autograd returns gradients for `hidden`, `key_value`, and `weight`; statistics and intermediate gradient accumulation use FP32.

The forward operator saves raw dot, normalized dot, gate, and reciprocal-standard-deviation statistics for backward. The backward operator reuses these statistics instead of repeating the corresponding reductions.

## Lookup metadata

Use `engram_unique_rows` to deduplicate global row IDs and `engram_owner_plan` to additionally construct EP owner IDs and send counts:

```python
from hyper_multicore.torch.ops import engram_owner_plan, engram_unique_rows

unique_ids, inverse = engram_unique_rows(global_ids, logical_rows)
unique_ids, inverse, owners, send_counts = engram_owner_plan(
    global_ids, logical_rows, rows_per_owner, ep_size
)
```

Both functions support CPU and NPU tensors. `engram_owner_plan` requires positive `rows_per_owner` and `ep_size`, and rejects a logical table larger than `rows_per_owner * ep_size`. The caller owns Host storage, EP collectives, embedding restoration, and sparse-gradient handling.

## Scope

The native gate is an operator-level API, not a complete Engram layer. N-gram hashing, WKV projection, Host-table storage, EP communication, and optimizer integration remain with the consuming model. No cross-version bitwise reproducibility is promised for BF16/FP16 execution or atomic gradient accumulation.

The standalone numerical regression is available through `tests/torch/test_engram.py`; metadata and input-validation unit tests are in `tests/ut/ops/test_engram.py`.
