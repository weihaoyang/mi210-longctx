"""CPU reference math for gfx90a wide AWQ packing, fused gate layouts, and bit-exact FP16 dequantization.

Uses only the Python standard library so external reviewers can verify bit-level
layout bijections and IEEE-754 binary16 dequantization on any CPU laptop without
ROCm, Triton, or GPU hardware.
"""

from __future__ import annotations

import math
import struct
from typing import Sequence

AWQ_FP16_BIAS_WORD = 0x64006400
AWQ_FP16_BIAS_HALF = 0x6400  # IEEE-754 binary16 for +1024.0 (2^10; 1 ULP == 1.0)
AWQ_MANTISSA_MASK_PAIR = 0x000F000F
CODEPAIR_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)

_F32_STRUCT = struct.Struct("<f")
_F16_STRUCT = struct.Struct("<e")
_U16_STRUCT = struct.Struct("<H")
_ALL_U16_BYTES = struct.pack("<65536H", *range(65536))
_FP16_TABLE: tuple[float, ...] = struct.unpack("<65536e", _ALL_U16_BYTES)
LOG2_E_F32 = _F32_STRUCT.unpack(_F32_STRUCT.pack(float.fromhex("0x1.715476p+0")))[0]


def f32(value: float, _pack=_F32_STRUCT.pack, _unpack=_F32_STRUCT.unpack) -> float:
    """Round a Python float to IEEE-754 binary32 (round-to-nearest-even)."""
    return _unpack(_pack(float(value)))[0]


def fp16_bits_to_float(bits: int, _table: tuple[float, ...] = _FP16_TABLE) -> float:
    """Decode a 16-bit unsigned integer as an IEEE-754 binary16 float."""
    return _table[bits & 0xFFFF]


def float_to_fp16_bits(value: float, _f16_pack=_F16_STRUCT.pack, _u16_unpack=_U16_STRUCT.unpack) -> int:
    """Round a Python float to IEEE-754 binary16 and return its unsigned 16-bit pattern."""
    return _u16_unpack(_f16_pack(float(value)))[0]


def signed16(bits: int) -> int:
    u = bits & 0xFFFF
    return u - 0x10000 if u & 0x8000 else u


def ordered_fp16_bits(bits: int) -> int:
    """Monotonic signed-magnitude rank of FP16 bits (treats -0.0 and +0.0 identically as 0)."""
    s = signed16(bits)
    return -32768 - s if s < 0 else s


def fp16_ulp_distance(actual_bits: int, expected_bits: int) -> int:
    return abs(ordered_fp16_bits(actual_bits) - ordered_fp16_bits(expected_bits))


def fp16_sub_bits(lhs_bits: int, rhs_bits: int) -> int:
    """Exact IEEE-754 binary16 subtraction `Half(lhs) - Half(rhs)`."""
    return float_to_fp16_bits(fp16_bits_to_float(lhs_bits) - fp16_bits_to_float(rhs_bits))


def fp16_mul_bits(lhs_bits: int, rhs_bits: int) -> int:
    """Exact IEEE-754 binary16 multiplication `Half(lhs) * Half(rhs)`."""
    return float_to_fp16_bits(fp16_bits_to_float(lhs_bits) * fp16_bits_to_float(rhs_bits))


def fp16_pair_word(word32: int) -> int:
    """Mirror `fp16_pair` in `native/gate8.hip`: `(bits & 0x000f000f) | 0x64006400`."""
    return ((word32 & 0xFFFFFFFF) & AWQ_MANTISSA_MASK_PAIR) | AWQ_FP16_BIAS_WORD


def encode_awq_metadata(scale_fp16_bits: int, zero_point: int) -> int:
    """Pack `(scale_fp16, 0x6400 + zero_point)` into one 32-bit AWQ group metadata word."""
    if not 0 <= zero_point <= 15:
        raise ValueError(f"AWQ zero_point must be in 0..15, got {zero_point}")
    return (((AWQ_FP16_BIAS_HALF + zero_point) & 0xFFFF) << 16) | (scale_fp16_bits & 0xFFFF)


def decode_awq_metadata(meta32: int) -> tuple[int, int]:
    """Return `(scale_fp16_bits, zero_fp16_bits)` from a 32-bit AWQ metadata word."""
    u = meta32 & 0xFFFFFFFF
    return u & 0xFFFF, (u >> 16) & 0xFFFF


def dequant_awq_nibble_fp16_bits(code: int, meta32: int) -> int:
    """Bit-exact mirror of `(Half(0x6400 | code) - Half(zero_bits)) * Half(scale_bits)`."""
    if not 0 <= code <= 15:
        raise ValueError(f"AWQ nibble code must be in 0..15, got {code}")
    scale_bits, zero_bits = decode_awq_metadata(meta32)
    biased_code_bits = AWQ_FP16_BIAS_HALF | code
    diff_bits = fp16_sub_bits(biased_code_bits, zero_bits)
    return fp16_mul_bits(diff_bits, scale_bits)


def unpack_halfpair_word_codes(word32: int) -> tuple[int, ...]:
    """Extract 8 INT4 codes in `HalfPairs` / `gate8.hip` MFMA consumption order.

    Sub-step j=0 extracts nibbles (0, 4, 1, 5); sub-step j=1 extracts (2, 6, 3, 7).
    """
    u = word32 & 0xFFFFFFFF
    out: list[int] = []
    for j in range(2):
        bits = u >> (8 * j)
        low = fp16_pair_word(bits)
        high = fp16_pair_word(bits >> 4)
        out.extend((
            (low & 0xFFFF) - AWQ_FP16_BIAS_HALF,
            ((low >> 16) & 0xFFFF) - AWQ_FP16_BIAS_HALF,
            (high & 0xFFFF) - AWQ_FP16_BIAS_HALF,
            ((high >> 16) & 0xFFFF) - AWQ_FP16_BIAS_HALF,
        ))
    return tuple(out)


def unpack_unpaired_word_codes(word32: int) -> tuple[int, ...]:
    """Extract 8 INT4 codes in unpaired `Splits=2` order `(0, 1, 2, 3, 4, 5, 6, 7)`."""
    u = word32 & 0xFFFFFFFF
    out: list[int] = []
    for j in range(2):
        bits = u >> (16 * j)
        low = (bits & 15) | ((bits & 240) << 12) | AWQ_FP16_BIAS_WORD
        high = ((bits >> 8) & 15) | ((bits & 61440) << 4) | AWQ_FP16_BIAS_WORD
        out.extend((
            (low & 0xFFFF) - AWQ_FP16_BIAS_HALF,
            ((low >> 16) & 0xFFFF) - AWQ_FP16_BIAS_HALF,
            (high & 0xFFFF) - AWQ_FP16_BIAS_HALF,
            ((high >> 16) & 0xFFFF) - AWQ_FP16_BIAS_HALF,
        ))
    return tuple(out)


def pair_word_codes(word32: int) -> int:
    """Permute 8 nibbles of `word32` by `CODEPAIR_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)`."""
    u = word32 & 0xFFFFFFFF
    return sum(((u >> (4 * old)) & 0xF) << (4 * new) for new, old in enumerate(CODEPAIR_ORDER))


def triton_dequant_paired_word_codes(paired_word32: int) -> tuple[int, ...]:
    """Mirror `_dequant(..., PAIRED_CODES=True)` shift extraction in `inplace-awq-down.patch`."""
    u = paired_word32 & 0xFFFFFFFF
    out: list[int] = []
    for digit in range(8):
        shift = ((digit // 2) + (digit % 2) * 4) * 4
        out.append((u >> shift) & 0xF)
    return tuple(out)


def pack_wide_slot(index: int, k: int, source: int = 32, width: int = 8) -> tuple[int, int]:
    """Map flat packed index `i` in `[0, width * k)` to `(row, col)` in `mi210_longctx.layout`."""
    if k <= 0 or k % 128 != 0:
        raise ValueError(f"k must be a positive multiple of 128, got {k}")
    if width != 8 or source not in (0, 16, 32):
        raise ValueError(f"Unsupported (source={source}, width={width})")
    if not 0 <= index < width * k:
        raise IndexError(index)
    tile = index // (width * 128)
    within = index % (width * 128)
    stripe = within // (width * 32)
    lane = (within % (width * 32)) // 8
    half = stripe * 8 + (within % 8)
    quartet = half // 4
    chunk = lane // width
    row = lane % width
    logical = quartet * 16 + chunk * 4
    if source == 32:
        exchange = ((logical >> 2) ^ (logical >> 3)) & 1
        kpos = logical ^ ((exchange << 2) | (exchange << 3))
    elif source == 16:
        kpos = (quartet // 2) * 32 + (quartet % 2) * 4 + chunk * 8
    else:
        kpos = logical
    col = tile * 128 + kpos + (half % 4)
    return row, col


def pack_wide_rows_bits(
    x_bits: Sequence[Sequence[int]],
    source: int = 32,
    width: int = 8,
) -> list[int]:
    """CPU bit-exact mirror of `pack_wide_rows` in `mi210_longctx/layout.py`."""
    rows = len(x_bits)
    if not 1 <= rows <= width:
        raise ValueError(f"Expected 1..{width} rows, got {rows}")
    k = len(x_bits[0])
    if any(len(r) != k for r in x_bits):
        raise ValueError("Ragged input rows")
    out = [0] * (width * k)
    for i in range(width * k):
        row, col = pack_wide_slot(i, k, source=source, width=width)
        out[i] = (x_bits[row][col] & 0xFFFF) if row < rows else 0
    return out


def unpack_wide_rows_bits(
    packed_bits: Sequence[int],
    rows: int,
    k: int,
    source: int = 32,
    width: int = 8,
    *,
    verify_zero_padding: bool = True,
) -> list[list[int]]:
    """Exact inverse of `pack_wide_rows_bits`; optionally verifies zero-filled padding rows."""
    if not 1 <= rows <= width:
        raise ValueError(f"Expected 1..{width} rows, got {rows}")
    if len(packed_bits) != width * k:
        raise ValueError(f"Expected {width * k} packed halfwords, got {len(packed_bits)}")
    out: list[list[int | None]] = [[None] * k for _ in range(rows)]
    for i, raw in enumerate(packed_bits):
        row, col = pack_wide_slot(i, k, source=source, width=width)
        val = raw & 0xFFFF
        if row < rows:
            if out[row][col] is not None:
                raise AssertionError(f"Duplicate packed write to ({row}, {col})")
            out[row][col] = val
        elif verify_zero_padding and val != 0:
            raise ValueError(f"Non-zero padded activation bit pattern 0x{val:04x} at row={row}, col={col}")
    for r in range(rows):
        for c in range(k):
            if out[r][c] is None:
                raise AssertionError(f"Unfilled coordinate ({r}, {c})")
    return [[int(v) for v in row] for row in out]  # type: ignore[arg-type]


def gate_stream_packed_out_address(row: int, col: int) -> int:
    """Exact mirror of `gate8_stream.hip` `PackedOut == true` write address."""
    slot = col % 128
    exchange = ((slot >> 2) ^ (slot >> 3)) & 1
    logical = slot ^ (exchange << 2) ^ (exchange << 3)
    quartet = logical // 16
    chunk4 = (logical % 16) // 4
    return (
        (col // 128) * 1024
        + (quartet // 2) * 256
        + (chunk4 * 8 + row) * 8
        + (quartet % 2) * 4
        + (logical % 4)
    )


def gcn_ds_bpermute_source_lane(lane: int, quartet: int) -> int:
    """Source lane of `gather_input<0>` (`__builtin_amdgcn_ds_bpermute`) in `native/gate8.hip`."""
    byte_addr = ((lane & ~12) | ((quartet & 3) << 2)) << 2
    return (byte_addr >> 2) & 63


def gcn_ds_swizzle_source_lane(lane: int, quartet: int) -> int:
    """Source lane of `gather_input<1>` (`__builtin_amdgcn_ds_swizzle`) in `native/gate8.hip`."""
    masks = (0x013, 0x093, 0x113, 0x193)
    imm = masks[quartet & 3]
    and_mask = imm & 0x1F
    or_mask = (imm >> 5) & 0x1F
    xor_mask = (imm >> 10) & 0x1F
    base = lane & ~31
    in_half_wave = lane & 31
    return base | (((in_half_wave & and_mask) | or_mask) ^ xor_mask)


def pack_halfpair_four_codes(c0: int, c1: int, c2: int, c3: int, c4: int, c5: int, c6: int, c7: int) -> int:
    """Pack 8 logical 4-bit codes `(c0..c7)` into one 32-bit half-pair word for `gate8.hip`.

    `unpack_halfpair_word_codes(word)` returns `(c0, c1, c2, c3, c4, c5, c6, c7)`.
    In nibble positions 0..7 of `word`:
      j=0 reads nibble (0, 4, 1, 5) -> (c0, c1, c2, c3)
      j=1 reads nibble (2, 6, 3, 7) -> (c4, c5, c6, c7)
    So nibble positions (0, 1, 2, 3, 4, 5, 6, 7) hold (c0, c2, c4, c6, c1, c3, c5, c7).
    """
    nibbles = (c0, c2, c4, c6, c1, c3, c5, c7)
    word = 0
    for pos, code in enumerate(nibbles):
        if not 0 <= code <= 15:
            raise ValueError(f"Invalid INT4 code {code}")
        word |= (code & 0xF) << (4 * pos)
    return word


def pack_gate_layout(
    codes_k_side_n: Sequence[Sequence[Sequence[int]]],
    meta_g_side_n: Sequence[Sequence[Sequence[int]]],
    layout: str = "tile_major",
) -> tuple[list[int], list[int]]:
    """Pack heterogeneous `[K, 2, N]` 4-bit gate/up codes & `[Groups, 2, N]` metadata.

    Supported layouts matching `native/gate8.hip` and `gate8_stream.hip`:
      - `"tile_major"`: variant 0 / variant 2 / `gate8_stream` (`PacketStride=0, Band=1`)
      - `"group_major"`: variant 1 (`PacketStride=-16, Band=Tiles`)
      - `"embedded_272"`: inline 272-word packets (`PacketStride=272, Band=1`)
    """
    k = len(codes_k_side_n)
    if k == 0 or k % 128 != 0:
        raise ValueError(f"K must be a positive multiple of 128, got {k}")
    n = len(codes_k_side_n[0][0])
    if n == 0 or n % 16 != 0:
        raise ValueError(f"N must be a positive multiple of 16, got {n}")
    groups = k // 128
    tiles = n // 16
    if len(meta_g_side_n) != groups:
        raise ValueError("Metadata group dimension mismatch")

    total_packets = groups * tiles * 2
    stride = 272 if layout == "embedded_272" else 256
    weight_words = [0] * (total_packets * stride)

    def packet_index(tile: int, group: int, side: int) -> int:
        if layout == "group_major":
            return (group * tiles + tile) * 2 + side
        if layout in ("tile_major", "embedded_272"):
            return (tile * groups + group) * 2 + side
        raise ValueError(f"Unknown gate layout {layout!r}")

    for group in range(groups):
        for tile in range(tiles):
            for side in range(2):
                pkt = packet_index(tile, group, side)
                base = pkt * stride
                for lane in range(64):
                    local = lane % 16
                    chunk = lane // 16
                    col = tile * 16 + local
                    for w_idx in range(4):
                        q0 = 2 * w_idx
                        q1 = 2 * w_idx + 1
                        k0 = group * 128 + q0 * 16 + chunk * 4
                        k1 = group * 128 + q1 * 16 + chunk * 4
                        c = [
                            codes_k_side_n[k0 + 0][side][col],
                            codes_k_side_n[k0 + 1][side][col],
                            codes_k_side_n[k0 + 2][side][col],
                            codes_k_side_n[k0 + 3][side][col],
                            codes_k_side_n[k1 + 0][side][col],
                            codes_k_side_n[k1 + 1][side][col],
                            codes_k_side_n[k1 + 2][side][col],
                            codes_k_side_n[k1 + 3][side][col],
                        ]
                        weight_words[base + lane * 4 + w_idx] = pack_halfpair_four_codes(*c)
                if layout == "embedded_272":
                    for local in range(16):
                        weight_words[base + 256 + local] = meta_g_side_n[group][side][tile * 16 + local] & 0xFFFFFFFF

    if layout == "tile_major":
        meta_words = [
            meta_g_side_n[group][side][col] & 0xFFFFFFFF
            for group in range(groups)
            for side in range(2)
            for col in range(n)
        ]
    elif layout == "group_major":
        meta_words = [0] * (total_packets * 16)
        for group in range(groups):
            for tile in range(tiles):
                for side in range(2):
                    pkt = packet_index(tile, group, side)
                    for local in range(16):
                        meta_words[pkt * 16 + local] = meta_g_side_n[group][side][tile * 16 + local] & 0xFFFFFFFF
    else:
        meta_words = []
    return weight_words, meta_words


def unpack_gate_layout(
    weight_words: Sequence[int],
    meta_words: Sequence[int],
    *,
    k: int,
    n: int,
    layout: str = "tile_major",
) -> tuple[list[list[list[int]]], list[list[list[int]]]]:
    """Exact inverse of `pack_gate_layout`: recovers `[K, 2, N]` codes and `[Groups, 2, N]` metadata."""
    groups = k // 128
    tiles = n // 16
    stride = 272 if layout == "embedded_272" else 256
    codes = [[[0] * n for _ in range(2)] for _ in range(k)]
    meta = [[[0] * n for _ in range(2)] for _ in range(groups)]

    def packet_index(tile: int, group: int, side: int) -> int:
        if layout == "group_major":
            return (group * tiles + tile) * 2 + side
        if layout in ("tile_major", "embedded_272"):
            return (tile * groups + group) * 2 + side
        raise ValueError(f"Unknown gate layout {layout!r}")

    for group in range(groups):
        for tile in range(tiles):
            for side in range(2):
                pkt = packet_index(tile, group, side)
                base = pkt * stride
                for lane in range(64):
                    local = lane % 16
                    chunk = lane // 16
                    col = tile * 16 + local
                    for w_idx in range(4):
                        c = unpack_halfpair_word_codes(weight_words[base + lane * 4 + w_idx])
                        k0 = group * 128 + (2 * w_idx) * 16 + chunk * 4
                        k1 = group * 128 + (2 * w_idx + 1) * 16 + chunk * 4
                        for e in range(4):
                            codes[k0 + e][side][col] = c[e]
                            codes[k1 + e][side][col] = c[4 + e]
                for local in range(16):
                    col = tile * 16 + local
                    if layout == "tile_major":
                        m = meta_words[group * (2 * n) + side * n + col]
                    elif layout == "group_major":
                        m = meta_words[pkt * 16 + local]
                    else:
                        m = weight_words[base + 256 + local]
                    meta[group][side][col] = m & 0xFFFFFFFF
    return codes, meta


def silu_product_hip_bits(gate_fp16_bits: int, up_fp16_bits: int) -> int:
    """Mirror `silu_product` / `gate_silu_value` in `native/gate8.hip` & `gate8_stream.hip`."""
    gate = f32(fp16_bits_to_float(gate_fp16_bits))
    up = f32(fp16_bits_to_float(up_fp16_bits))
    exponent = f32(f32(-gate) * LOG2_E_F32)
    exp2_val = 0.0 if exponent < -149.0 else (math.inf if exponent > 128.0 else f32(math.pow(2.0, exponent)))
    sigmoid = f32(1.0 / f32(1.0 + exp2_val))
    activated = f32(gate * sigmoid)
    result = f32(activated * up)
    return float_to_fp16_bits(result)


def silu_product_fp64_bits(gate_fp16_bits: int, up_fp16_bits: int) -> int:
    """Mirror `gate8_smoke.py` double-precision SiLU reference rounded to FP16."""
    gate = fp16_bits_to_float(gate_fp16_bits)
    up = fp16_bits_to_float(up_fp16_bits)
    sigmoid = 1.0 / (1.0 + math.exp(-gate)) if gate >= -709.0 else 0.0
    return float_to_fp16_bits(gate * sigmoid * up)


def simulate_gate_kernel_bits(
    packed_x_bits: Sequence[int],
    weight_words: Sequence[int],
    meta_words: Sequence[int],
    *,
    k: int,
    n: int,
    rows: int = 8,
    variant: int = 0,
    layout: str | None = None,
    packed_out: bool = False,
) -> list[int] | list[list[int]]:
    """Simulate `gate_paired_inline_group` (`native/gate8.hip`) & `gate_stream` (`gate8_stream.hip`).

    Executes the exact block/wave/lane/quartet MFMA `16x16x16f16` dot-product
    structure, independent FP16 rounding of `gate` (`side=0`) and `up` (`side=1`),
    and optional `PackedOut` striped output addressing.
    """
    if not 5 <= rows <= 8:
        raise ValueError(f"rows must be in 5..8, got {rows}")
    if variant not in (0, 1, 2):
        raise ValueError(f"variant must be 0, 1, or 2, got {variant}")
    if packed_out and n % 128 != 0:
        raise ValueError(f"PackedOut requires N divisible by 128, got {n}")
    effective_layout = layout or ("group_major" if variant == 1 else "tile_major")
    pairs_per_block = 1 if variant == 2 else 2
    groups = k // 128
    tiles = n // 16
    if tiles % pairs_per_block != 0:
        raise ValueError(f"Tiles ({tiles}) not divisible by Pairs ({pairs_per_block})")
    stride = 272 if effective_layout == "embedded_272" else 256

    out_flat = [0] * (8 * n)
    packed_x_vals = [fp16_bits_to_float(b) for b in packed_x_bits]
    for block_x in range(tiles // pairs_per_block):
        up_lds = [[[0] * 16 for _ in range(8)] for _ in range(pairs_per_block)]
        gate_fp16 = [[[0] * 16 for _ in range(8)] for _ in range(pairs_per_block)]
        for wave in range(pairs_per_block * 2):
            side = wave % 2
            pair = wave // 2
            tile = block_x * pairs_per_block + pair
            # Each MFMA 16x16x16f16 accumulates across 4 chunks of 4 K-elements per quartet.
            acc = [[0.0] * 16 for _ in range(8)]
            for group in range(groups):
                if effective_layout == "group_major":
                    pkt = (group * tiles + tile) * 2 + side
                else:
                    pkt = (tile * groups + group) * 2 + side
                w_base = pkt * stride
                meta_col = [0] * 16
                for local in range(16):
                    col = tile * 16 + local
                    if effective_layout == "tile_major":
                        meta_col[local] = meta_words[group * (2 * n) + side * n + col]
                    elif effective_layout == "group_major":
                        meta_col[local] = meta_words[pkt * 16 + local]
                    else:
                        meta_col[local] = weight_words[w_base + 256 + local]

                dequant_lut = [
                    [fp16_bits_to_float(dequant_awq_nibble_fp16_bits(c, meta_col[local])) for c in range(16)]
                    for local in range(16)
                ]
                unpacked_lane_words = [
                    [unpack_halfpair_word_codes(weight_words[w_base + lane * 4 + s]) for s in range(4)]
                    for lane in range(64)
                ]
                packed_x_f32_base = group * 1024

                for quartet in range(8):
                    stripe = quartet // 2
                    sub = quartet % 2
                    c_off = 4 * sub
                    # Product of any two finite FP16 values (<= 22-bit significand) is exact in FP32;
                    # only the FP32 accumulator additions round to binary32.
                    for row in range(8):
                        for local in range(16):
                            dot16 = 0.0
                            col_lut = dequant_lut[local]
                            for chunk in range(4):
                                lane = chunk * 16 + local
                                codes8 = unpacked_lane_words[lane][stripe]
                                act_base = packed_x_f32_base + ((chunk + stripe * 4) * 8 + row) * 8 + c_off
                                for elem in range(4):
                                    dot16 = f32(dot16 + packed_x_vals[act_base + elem] * col_lut[codes8[c_off + elem]])
                            acc[row][local] = f32(acc[row][local] + dot16)

            for row in range(8):
                for local in range(16):
                    rounded = float_to_fp16_bits(acc[row][local])
                    if side == 1:
                        up_lds[pair][row][local] = rounded
                    else:
                        gate_fp16[pair][row][local] = rounded

        for pair in range(pairs_per_block):
            tile = block_x * pairs_per_block + pair
            for row in range(8):
                for local in range(16):
                    col = tile * 16 + local
                    addr = gate_stream_packed_out_address(row, col) if packed_out else (row * n + col)
                    out_flat[addr] = (
                        0 if row >= rows else silu_product_hip_bits(gate_fp16[pair][row][local], up_lds[pair][row][local])
                    )

    if packed_out:
        return out_flat
    return [out_flat[r * n : (r + 1) * n] for r in range(8)]


def reference_gate_dense_bits(
    x_bits: Sequence[Sequence[int]],
    codes_k_side_n: Sequence[Sequence[Sequence[int]]],
    meta_g_side_n: Sequence[Sequence[Sequence[int]]],
    *,
    fp64_silu: bool = False,
) -> list[list[int]]:
    """Independent mathematical dense matrix reference for fused AWQ gate/up projection."""
    rows = len(x_bits)
    k = len(x_bits[0])
    n = len(codes_k_side_n[0][0])
    groups = k // 128

    dequant_group_col = [
        [
            [
                [fp16_bits_to_float(dequant_awq_nibble_fp16_bits(c, meta_g_side_n[g][side][col])) for c in range(16)]
                for col in range(n)
            ]
            for side in range(2)
        ]
        for g in range(groups)
    ]

    out: list[list[int]] = [[0] * n for _ in range(8)]
    for r in range(rows):
        x_row = [fp16_bits_to_float(bits) for bits in x_bits[r]]
        for col in range(n):
            proj_bits = [0, 0]
            for side in range(2):
                acc = 0.0
                for g in range(groups):
                    lut = dequant_group_col[g][side][col]
                    for q in range(8):
                        dot16 = 0.0
                        k_base = g * 128 + q * 16
                        for idx in range(16):
                            dot16 = f32(dot16 + x_row[k_base + idx] * lut[codes_k_side_n[k_base + idx][side][col]])
                        acc = f32(acc + dot16)
                proj_bits[side] = float_to_fp16_bits(acc)
            out[r][col] = (
                silu_product_fp64_bits(proj_bits[0], proj_bits[1])
                if fp64_silu
                else silu_product_hip_bits(proj_bits[0], proj_bits[1])
            )
    return out
