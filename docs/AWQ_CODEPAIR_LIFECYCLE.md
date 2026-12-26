# Code-pair projection: setup vs. steady state

The [two independent single-GPU receipts](../results/awq-codepair-independent-gpu.json) compare the same synthetic weight codes and metadata using the same split, tiling and prefetch settings. They measure the HIP out-of-place packing kernel separately from the hot projection. They do not measure initialization or full-model serving.

| Independent run | Control projection | Paired projection | One HIP packing (median) | Conditional break-even |
| --- | ---: | ---: | ---: | ---: |
| 1 | 44.56 µs | 38.80 µs | 47.84 µs | 9 projections |
| 2 | 44.24 µs | 39.20 µs | 48.64 µs | 10 projections |

If (and only if) the additional packing cost is paid once, the estimated difference is `packing + calls * (paired - control)`. At nine calls the separate medians predict −4.00 µs and +3.28 µs respectively; the sign is not stable. If packing is paid on every call, the candidate would instead cost 86.64/87.84 µs, versus 44.56/44.24 µs. This is arithmetic on separate medians, not a measurement of the combined sequence, a latency SLA, or tokens/s.

## Where packing occurs in the integration

The public [in-place patch](../integration/inplace-awq-down.patch) adds this operation within `AWQLinearKernel.process_weights_after_loading`, after the common ordered weight repack and group metadata preparation. The flag `SGLANG_GFX90A_AWQ_INPLACE_CODES_LIB`, shape (8704, 5120, 32, 2) and down-projection prefix must all match. `pair_in_place(packed)` mutates the layer's existing packed int32 qweight; that is 5,570,560 words = 21.25 MiB per matching local projection. It uses Triton, not the out-of-place HIP packing timed in the standalone test. The candidate has no second permanent qweight allocated by this step; the smoke keeps original and paired buffers to compare the two. Both paths also retain common scales, zeros and packed metadata.

The packed activation route uses `PackedWideDown` and a native paired projection. The compact tensor route separately packs *activations* per invocation when needed; that is not the weight pairing cost. The dequantization branch gets a paired-code flag so it can interpret the altered layout. The unpaired integrated wide fallback uses method 5, whereas the isolated comparison deliberately uses method 6 to match candidate tiling and prefetch. Thus the synthetic 11.4–12.9% latency gain is not a measured speedup of the serving fallback.

Before any serving claim, measure both actual load paths (including JIT, repack, and final resident allocations), prove once-per-freshly-loaded-weight pairing and record actual branch dispatch. Do not reapply the non-idempotent permutation to already-paired data. Keep the weight setup and activation packing distinct. Report full request correctness and latency independently, not by converting operator calls into tokens.
