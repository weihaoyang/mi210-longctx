"""Model-free reference and isolated GPU smoke for AWQ code-pair projection."""

import argparse
import ctypes
import json
from pathlib import Path
import random
from statistics import median

K, N = 8704, 5120
WORDS = K * N // 8
ORDER = (0, 2, 4, 6, 1, 3, 5, 7)


def pair_reference(word):
    return sum(((word >> (4 * old)) & 15) << (4 * new) for new, old in enumerate(ORDER))


def pair_bitops(word):
    """Host mirror of pair_codes; the permutation oracle above is independent."""
    return ((word & 0xf000000f) | ((word & 0x000000f0) << 12) |
            ((word & 0x00000f00) >> 4) | ((word & 0x0000f000) << 8) |
            ((word & 0x000f0000) >> 8) | ((word & 0x00f00000) << 4) |
            ((word & 0x0f000000) >> 12))


def consumer_codes(word, paired):
    result = []
    for j in range(2):
        bits = word >> (8 * j if paired else 16 * j)
        if paired:
            result.extend((bits & 15, (bits >> 16) & 15, (bits >> 4) & 15, (bits >> 20) & 15))
        else:
            result.extend((bits & 15, (bits >> 4) & 15, (bits >> 8) & 15, (bits >> 12) & 15))
    return tuple(result)


def fixture_words():
    basis = [code << (4 * pos) for pos in range(8) for code in range(16)]
    rng = random.Random(210)
    return [0, 0xffffffff, 0x76543210, 0xfedcba98, *basis,
            *(rng.getrandbits(32) for _ in range(4096))]


def signed32(word):
    return word if word < 1 << 31 else word - (1 << 32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, default=Path(__file__).resolve().parents[1] / "build/wide")
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--heterogeneous-metadata", action="store_true",
                   help="Also check group/column-dependent scales and zero points")
    args = p.parse_args()
    if args.iterations < 1:
        p.error("Iterations must be positive")

    import torch
    from .layout import pack

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one exclusive ROCm device")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a":
        raise RuntimeError("This smoke targets gfx90a")

    paired_lib = ctypes.CDLL(str(args.build_dir.resolve() / "libawq_codepair.so"))
    baseline_lib = ctypes.CDLL(str(args.build_dir.resolve() / "libwide_awq_stream.so"))
    ptr, i32 = ctypes.c_void_p, ctypes.c_int
    pack_codes = paired_lib.mi210_awq_pack_codes
    pack_codes.argtypes = [ptr] * 3
    pack_codes.restype = i32
    down = paired_lib.mi210_awq_down_codes
    down.argtypes = [ptr] * 5
    down.restype = i32
    baseline = baseline_lib.launch_stream
    baseline.argtypes = [i32] * 3 + [ptr] * 5
    baseline.restype = i32
    stream = torch.cuda.current_stream().cuda_stream
    device = "cuda"

    def check(status):
        if status:
            raise RuntimeError(f"HIP launch status {status}")

    def fill_words(words):
        chunk = torch.tensor([signed32(w) for w in words], dtype=torch.int32)
        return chunk.repeat((WORDS + len(words) - 1) // len(words))[:WORDS].to(device)

    mixed = fixture_words()
    old = fill_words(mixed)
    packed = torch.empty_like(old)
    expected_pair = fill_words([pair_reference(w) for w in mixed])
    check(pack_codes(old.data_ptr(), packed.data_ptr(), stream))
    torch.cuda.synchronize()
    if not torch.equal(packed, expected_pair):
        raise AssertionError("Code-pair permutation differs from the host oracle")
    del expected_pair

    # Same logical codes and metadata, identical split/tiling/prefetch settings.
    # Both kernels return eight FP16 rows; a seven-row input is zero-padded.
    def compare_projection(original, paired, scale_metadata, rows):
        x = ((torch.arange(rows*K, device=device) % 11 - 5) / 8).to(torch.float16).reshape(rows, K)
        striped = pack(x, 32, 8)
        a = torch.empty((8, N), dtype=torch.float16, device=device)
        b = torch.empty_like(a)

        def control():
            check(baseline(6, K, N, striped.data_ptr(), original.data_ptr(), scale_metadata.data_ptr(), a.data_ptr(), stream))

        def candidate():
            check(down(striped.data_ptr(), paired.data_ptr(), scale_metadata.data_ptr(), b.data_ptr(), stream))

        control()
        candidate()
        torch.cuda.synchronize()
        if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
            raise AssertionError("Projection output differs at FP16-bit level")
        if torch.count_nonzero(b[rows:]).item():
            raise AssertionError("Padding rows are nonzero")
        return x, b, control, candidate

    metadata = torch.full((K // 128, N), 0x64003000, dtype=torch.int32, device=device)
    codes = torch.arange(N, device=device, dtype=torch.int64) % 16
    physical = codes.view(N // 16, 16)[:, torch.arange(64, device=device) % 16]
    uniform = ((physical[:, :, None] * 0x11111111).to(torch.int32)
               .expand(-1, -1, 4).unsqueeze(0).expand(K // 128, -1, -1, -1).contiguous()).reshape(-1)
    uniform_pair = torch.empty_like(uniform)
    check(pack_codes(uniform.data_ptr(), uniform_pair.data_ptr(), stream))
    x, output, _, _ = compare_projection(uniform, uniform_pair, metadata, 7)
    expected = (x.float().sum(dim=1, keepdim=True) * codes * 0.125).to(torch.float16)
    # A zero-weight column accumulates from +0; the factored expression can create -0.
    expected[:, codes == 0] = 0
    if not torch.equal(output[:7].view(torch.int16), expected.view(torch.int16)):
        raise AssertionError("Uniform-column projection differs from analytical oracle")
    if args.heterogeneous_metadata:
        # Dyadic scales and integer zero points permit an independent FP32 reference.
        groups = torch.arange(K // 128, device=device)[:, None]
        columns = torch.arange(N, device=device)[None, :]
        shift = (groups + columns) % 3
        zeros = (3 * groups + columns) % 16
        # Half encodings: 1/16, 1/8, 1/4 and 1024 + zero point.
        scales_bits = 0x2c00 + shift * 0x0400
        varied = (((0x6400 + zeros) << 16) | scales_bits).to(torch.int32)
        varied_x, varied_out, _, _ = compare_projection(uniform, uniform_pair, varied, 7)
        group_sums = varied_x.cpu().float().reshape(7, K // 128, 128).sum(dim=2)
        effective_weights = (codes.cpu() - zeros.cpu()).float() * (2.0 ** (shift.cpu().float() - 4))
        analytical = (group_sums @ effective_weights).to(torch.float16)
        analytical[analytical == 0] = 0
        if not torch.equal(varied_out[:7].cpu().view(torch.int16), analytical.view(torch.int16)):
            raise AssertionError("Heterogeneous metadata differs from analytical oracle")
        compare_projection(old, packed, varied, 8)
    del uniform, uniform_pair

    _, _, control, candidate = compare_projection(old, packed, metadata, 8)

    def device_ms(op):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        op()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)

    for _ in range(5):
        control()
        candidate()
    torch.cuda.synchronize()
    times = {"control": [], "candidate": []}
    for i in range(args.iterations):
        pair = (("control", control), ("candidate", candidate))
        for name, op in pair if i % 2 == 0 else reversed(pair):
            times[name].append(device_ms(op))
    print(json.dumps({"scope": "synthetic operator only, one gfx90a GPU", "weights_words": WORDS,
                      "mixed_pack_equal": True, "uniform_reference_equal": True,
                      "mixed_fp16_equal": True, "heterogeneous_metadata_equal": True if args.heterogeneous_metadata else None,
                      "iterations": args.iterations,
                      "projection_median_ms": {k: median(v) for k, v in times.items()},
                      "projection_samples_ms": times,
                      "packing_samples_ms": [device_ms(lambda: check(pack_codes(old.data_ptr(), packed.data_ptr(), stream))) for _ in range(5)]}, indent=2))


if __name__ == "__main__":
    main()
