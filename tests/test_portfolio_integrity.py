"""Automated Reproducibility, Receipt Traceability & AWQ Layout Parity Test Suite.

Verifies on CPU (without SSH, GPUs, or model weights):
  1. Every numeric claim and relative link in README.md, README.zh-CN.md, and
     summary tables traces back to a committed receipt in results/*.json, with
     all pinned source/binary SHA-256 digests intact.
  2. The 8f95cdb short-streaming invariant holds across all committed receipts
     and streaming tools: single-frame or tied-timestamp streams never invent
     zero or TTFT-derived decode rates, and missing shared batch windows never
     invent per-stream overlap rates.
  3. Fused AWQ gate & wide projection packing/unpacking layouts, `PackedOut`
     striped addressing, GCN `ds_bpermute`/`ds_swizzle` lane gather, `0x6400`
     FP16 bias-trick dequantization, and `pair_codes` nibble permutations are
     bit-exact on CPU across pure-Python, NumPy, and PyTorch references.
  4. The standalone receipt validator CLI (`python -m mi210_longctx.verify_receipts`
     and `python scripts/verify_receipts.py`) completes in < 2 seconds.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter
import unittest
from unittest.mock import patch

from mi210_longctx.awq_reference import (
    AWQ_FP16_BIAS_HALF,
    dequant_awq_nibble_fp16_bits,
    encode_awq_metadata,
    f32,
    float_to_fp16_bits,
    fp16_bits_to_float,
    fp16_ulp_distance,
    gate_stream_packed_out_address,
    gcn_ds_bpermute_source_lane,
    gcn_ds_swizzle_source_lane,
    ordered_fp16_bits,
    pack_gate_layout,
    pack_wide_rows_bits,
    pack_wide_slot,
    pair_word_codes,
    reference_gate_dense_bits,
    silu_product_fp64_bits,
    silu_product_hip_bits,
    simulate_gate_kernel_bits,
    triton_dequant_paired_word_codes,
    unpack_gate_layout,
    unpack_halfpair_word_codes,
    unpack_unpaired_word_codes,
    unpack_wide_rows_bits,
)
from mi210_longctx.codepair_smoke import consumer_codes, fixture_words, pair_bitops, pair_reference
from mi210_longctx.dialogue_speed import digest, measure, overlap_rates, overlap_token_counts, stream_requests
from mi210_longctx.replay_compare import compare, decode_rate
from mi210_longctx.verify_dialogue import check as verify_dialogue_check
from mi210_longctx.verify_receipts import (
    audit_streaming_receipt_invariants,
    validate_portfolio,
    verify_markdown_links,
    verify_readme_and_doc_claims,
    verify_source_and_binary_hashes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


class _FakeSseResponse(list):
    def __enter__(self):
        return iter(self)

    def __exit__(self, *args):
        return False


def _sse_event(ids, total, reason=None, prompt_tokens=4, cached_tokens=0, **extra):
    meta = {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": total,
        "finish_reason": reason,
        "output_token_logprobs": [[-0.25, tok, None] for tok in ids],
        "output_top_logprobs": [[[-0.25, tok, None]] for tok in ids],
    }
    payload = {"output_ids": ids, "meta_info": meta, **extra}
    return b"data: " + json.dumps(payload).encode() + b"\n"


class PortfolioReadmeAndReceiptTraceabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt_paths = sorted((REPO_ROOT / "results").glob("*.json"))
        cls.receipts = {
            p.name: json.loads(p.read_text(encoding="utf-8-sig"))
            for p in cls.receipt_paths
        }

    def test_all_committed_receipts_parse_strictly_with_finite_values(self):
        self.assertGreaterEqual(len(self.receipt_paths), 37)
        summary = validate_portfolio(REPO_ROOT)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["receipts_verified"], len(self.receipt_paths))
        self.assertGreaterEqual(summary["readme_and_doc_claims_verified"], 60)
        self.assertGreaterEqual(summary["sha256_pins_verified"], 19)

    def test_all_markdown_links_and_assets_resolve_and_catch_broken_links(self):
        count = verify_markdown_links(REPO_ROOT)
        self.assertGreaterEqual(count, 90)

        with tempfile.TemporaryDirectory() as tmp:
            temp_root = Path(tmp)
            for sub in ("README.md", "README.zh-CN.md", "LICENSE", "NOTICE"):
                shutil.copy2(REPO_ROOT / sub, temp_root / sub)
            for folder in ("docs", "integration", "results", "mi210_longctx", "assets"):
                shutil.copytree(REPO_ROOT / folder, temp_root / folder)
            (temp_root / "README.md").write_text(
                (temp_root / "README.md").read_text(encoding="utf-8")
                + "\n[Broken receipt](results/does-not-exist.json)\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "broken relative link"):
                verify_markdown_links(temp_root)

    def test_bilingual_readme_headline_and_ab_tables_trace_to_receipts(self):
        single = self.receipts["real-dialogue-single.json"]
        parity = single["output_parity_replay"]
        self.assertEqual(single["prompt_tokens"], 283)
        self.assertEqual(single["output_tokens"], 256)
        self.assertEqual(single["context_capacity"], 262144)
        self.assertEqual(parity["bit_exact_phases"], 4)
        self.assertEqual(round(parity["control_decode_tokens_per_second"][0], 2), 54.73)
        self.assertEqual(round(parity["optimized_decode_tokens_per_second"][0], 2), 122.86)
        warm = parity["optimized_decode_tokens_per_second"][1:]
        self.assertEqual((round(min(warm), 2), round(max(warm), 2)), (126.67, 127.38))

        eight = self.receipts["real-dialogue-eight.json"]
        self.assertEqual((min(eight["before"][0]["input_tokens"]), max(eight["before"][0]["input_tokens"])), (58, 70))
        before_ov = [r for p in eight["before"] for r in p["overlap_decode_tokens_per_second"]]
        after_ov = [r for p in eight["after"] for r in p["overlap_decode_tokens_per_second"]]
        self.assertEqual((round(min(before_ov), 2), round(max(before_ov), 2)), (8.17, 10.67))
        self.assertEqual((round(min(after_ov), 2), round(max(after_ov), 2)), (24.71, 30.57))
        self.assertEqual(
            (round(min(eight["before"][0]["ttft_seconds"]), 2), round(max(eight["before"][0]["ttft_seconds"]), 2)),
            (2.99, 3.21),
        )
        self.assertEqual(
            (round(min(eight["after"][0]["ttft_seconds"]), 2), round(max(eight["after"][0]["ttft_seconds"]), 2)),
            (17.49, 18.87),
        )
        self.assertEqual(eight["comparison_pairs"], 32)
        self.assertEqual(eight["matching_pairs_by_field"]["output_ids"], 5)
        self.assertEqual(eight["matching_pairs_by_field"]["logprobs"], 0)
        self.assertEqual(eight["matching_pairs_by_field"]["top5"], 0)

        xgmi = self.receipts["batch-verify-tp2-real-dialogues.json"]
        rccl3 = [p["median_overlap_tokens_per_second"] for p in xgmi["rccl"][:3]]
        staged3 = [p["median_overlap_tokens_per_second"] for p in xgmi["staged_tp2"][:3]]
        self.assertEqual((round(min(rccl3), 2), round(max(rccl3), 2)), (27.22, 28.00))
        self.assertEqual((round(min(staged3), 2), round(max(staged3), 2)), (28.99, 29.53))
        self.assertLess(xgmi["rccl"][3]["median_overlap_tokens_per_second"], min(rccl3))

        pv = self.receipts["single-pv-byte-permute.json"]
        incumbent = [r["paired_milliseconds"][0] for r in pv["best_by_device_nodes_and_decoder"]]
        self.assertEqual((round(min(incumbent), 2), round(max(incumbent), 2)), (1.07, 1.10))

        ops = self.receipts["operators.json"]
        self.assertEqual(round(ops["details"]["7"]["previous_four_and_wide_awq_weighted_ms"][1], 2), 14.71)
        self.assertEqual(round(ops["details"]["7"]["striped_four_and_wide_awq_weighted_ms"][1], 2), 9.80)

        gdn = self.receipts["compact-gdn-and-pv.json"]["batched_gdn"]
        self.assertEqual((gdn["batch"], gdn["layers"], gdn["net_scratch_saved_gib_per_card"]), (8, 48, 1.94))

        ar56 = [r for r in self.receipts["batch-verify-tp2-ar.json"]["results"] if r["rows"] == 56]
        self.assertEqual(round(median(r["median_microseconds"]["rccl"] for r in ar56)), 51)
        self.assertEqual(round(median(r["median_microseconds"]["staged"] for r in ar56)), 32)

        greset = self.receipts["graph-capture-reset.json"]
        self.assertEqual([r["replay_length"] for r in greset], [254979, 254979])
        self.assertEqual([r["fixed_wrong_fp16"] for r in greset], [0, 0])

        fusion = self.receipts["single-qk-pv-fusion.json"]
        fastest = [r["median_ms"][1] for r in fusion["rows"] if r["mode"] == [2, 128, 2]]
        self.assertEqual(fusion["cases"], 96)
        self.assertEqual((round(min(fastest), 2), round(max(fastest), 2)), (2.34, 2.35))

    def test_codepair_dispatch_lifecycle_and_budget_arithmetic_trace_to_receipts(self):
        cp = self.receipts["awq-codepair-independent-gpu.json"]
        r0, r1 = cp["runs"]
        c1, p1 = r0["projection_median_ms"]["control"] * 1000, r0["projection_median_ms"]["candidate"] * 1000
        c2, p2 = r1["projection_median_ms"]["control"] * 1000, r1["projection_median_ms"]["candidate"] * 1000
        pack1, pack2 = median(r0["packing_samples_ms"]) * 1000, median(r1["packing_samples_ms"]) * 1000
        self.assertEqual((round(c1, 2), round(p1, 2), round(pack1, 2)), (44.56, 38.80, 47.84))
        self.assertEqual((round(c2, 2), round(p2, 2), round(pack2, 2)), (44.24, 39.20, 48.64))
        self.assertEqual((round((c1 - p1) / c1 * 100, 1), round((c2 - p2) / c2 * 100, 1)), (12.9, 11.4))
        self.assertEqual((math.ceil(pack1 / (c1 - p1)), math.ceil(pack2 / (c2 - p2))), (9, 10))

        disp = self.receipts["awq-codepair-standalone-dispatch.json"]["profiled_run"]
        self.assertEqual([op["count"] for op in disp["operations"]], [8, 8, 7])
        self.assertEqual(disp["target_dispatches"], 23)
        self.assertEqual(disp["target_hip_launch_correlations"], 23)

        claims_count = verify_readme_and_doc_claims(REPO_ROOT, self.receipts)
        self.assertGreaterEqual(claims_count, 60)

    def test_tamper_detection_on_drifted_readme_claim_or_pinned_source_hash(self):
        # 1. Tampering a numeric claim in a receipt must fail README claim verification
        drifted = copy.deepcopy(self.receipts)
        drifted["real-dialogue-single.json"]["output_parity_replay"]["optimized_decode_tokens_per_second"][0] = 199.99
        with self.assertRaisesRegex(ValueError, "expected receipt-backed claim"):
            verify_readme_and_doc_claims(REPO_ROOT, drifted)

        # 2. Tampering a pinned binary SHA-256 across receipts must fail provenance check
        drifted_bin = copy.deepcopy(self.receipts)
        drifted_bin["inplace-awq-down.json"]["gpu_library_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "gpu_library_sha256"):
            verify_source_and_binary_hashes(REPO_ROOT, drifted_bin)


class ShortStreamingReceipt8f95cdbInvariantTests(unittest.TestCase):
    def test_all_committed_receipts_pass_8f95cdb_and_honest_scope_audit(self):
        total_nodes = 0
        for path in sorted((REPO_ROOT / "results").glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            total_nodes += audit_streaming_receipt_invariants(payload, path.name)
        self.assertGreaterEqual(total_nodes, 15)

        single = json.loads((REPO_ROOT / "results" / "real-dialogue-single.json").read_text(encoding="utf-8-sig"))
        self.assertFalse(single["optimized_before_prefill_fix"]["complete_throughput_receipt"])
        self.assertNotIn("decode_tokens_per_second", single["optimized_before_prefill_fix"])
        self.assertFalse(single["near_full_window_acceptance"])

    def test_single_frame_and_tied_timestamp_streams_keep_hashes_with_null_decode_rate(self):
        # Single SSE frame delivering all 3 tokens at once
        events_1frame = [_sse_event([10, 20, 30], 3, {"type": "stop"}), b"data: [DONE]\n"]
        with patch("mi210_longctx.dialogue_speed.urlopen", return_value=_FakeSseResponse(events_1frame)), \
             patch("mi210_longctx.dialogue_speed.perf_counter", side_effect=[10.0, 10.5, 10.6]):
            rows, _ = stream_requests("http://127.0.0.1:30000", [[1, 2, 3, 4]], 4, 10,
                                      verify_output=True, trace_output=True)
        row = rows[0]
        self.assertEqual(row["token_frames"], 1)
        self.assertEqual(row["first_frame_tokens"], 3)
        self.assertEqual(row["completion_tokens"], 3)
        self.assertEqual(row["decode_seconds"], 0.0)
        self.assertIsNone(row["decode_tokens_per_second"])
        self.assertAlmostEqual(row["request_tokens_per_second"], 3 / 0.5)
        self.assertEqual(row["output_sha256"]["token_ids"], digest([10, 20, 30]))
        self.assertIsNone(decode_rate(row))
        self.assertGreaterEqual(audit_streaming_receipt_invariants(row, "single_frame"), 1)

        # Two SSE frames arriving at tied monotonic timestamps (decode_seconds == 0)
        events_tied = [
            _sse_event([10], 1),
            _sse_event([20, 30], 3, {"type": "length"}),
            b"data: [DONE]\n",
        ]
        with patch("mi210_longctx.dialogue_speed.urlopen", return_value=_FakeSseResponse(events_tied)), \
             patch("mi210_longctx.dialogue_speed.perf_counter", side_effect=[5.0, 5.25, 5.25, 5.25]):
            tied_rows, _ = stream_requests("http://127.0.0.1:30000", [[1, 2, 3, 4]], 3, 10, verify_output=True)
        self.assertEqual(tied_rows[0]["token_frames"], 2)
        self.assertEqual(tied_rows[0]["decode_seconds"], 0.0)
        self.assertIsNone(tied_rows[0]["decode_tokens_per_second"])
        self.assertGreaterEqual(audit_streaming_receipt_invariants(tied_rows[0], "tied_frames"), 1)

    def test_all_unmeasurable_warm_replays_produce_null_median_and_zero_sample_count(self):
        one_frame = {
            "prompt_tokens": 4,
            "cached_tokens": 0,
            "completion_tokens": 2,
            "first_frame_tokens": 2,
            "token_frames": 1,
            "request_started_at_utc": "2026-12-29T00:00:00+00:00",
            "ttft_seconds": 0.2,
            "time_to_last_token_seconds": 0.2,
            "decode_seconds": 0.0,
            "decode_tokens_per_second": None,
            "request_tokens_per_second": 10.0,
            "spec_accept_length": None,
            "finish_reason": {"type": "stop"},
        }
        warm_frame = {**one_frame, "cached_tokens": 4}
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "prompt.json"
            archive.write_text(json.dumps({"input_ids": [1, 2, 3, 4]}), encoding="utf-8")
            with patch("mi210_longctx.dialogue_speed.stream", side_effect=[one_frame, warm_frame, warm_frame]):
                report = measure("http://test.invalid", "unused", archive, 4, 2, 5)
        self.assertEqual(report["replay_decode_rate_samples"], 0)
        self.assertIsNone(report["replay_median_decode_tokens_per_second"])
        self.assertGreaterEqual(audit_streaming_receipt_invariants(report, "all_short_replays"), 3)

    def test_disjoint_concurrent_streams_produce_empty_overlap_and_fail_speed_gate(self):
        # Stream 0 finishes at t=0.4 before Stream 1 starts at t=0.5 -> no shared decode window
        disjoint_frames = [[(0.1, 1), (0.4, 8)], [(0.5, 1), (0.9, 8)]]
        self.assertEqual(overlap_token_counts(disjoint_frames), (0, []))
        self.assertEqual(overlap_rates(disjoint_frames), (0, []))

    def test_validator_rejects_fabricated_zero_or_ttft_decode_rates_and_fake_overlaps(self):
        valid_single_frame = {
            "prompt_tokens": 283,
            "cached_tokens": 0,
            "completion_tokens": 4,
            "first_frame_tokens": 4,
            "token_frames": 1,
            "ttft_seconds": 0.4,
            "time_to_last_token_seconds": 0.4,
            "decode_seconds": 0.0,
            "decode_tokens_per_second": None,
            "request_tokens_per_second": 10.0,
            "finish_reason": {"type": "stop"},
        }
        audit_streaming_receipt_invariants(valid_single_frame, "valid")

        # Violation A: inventing 0.0 tokens/s on a 1-frame response
        zero_rate = {**valid_single_frame, "decode_tokens_per_second": 0.0}
        with self.assertRaisesRegex(ValueError, "8f95cdb violation"):
            audit_streaming_receipt_invariants(zero_rate, "zero_rate")
        with self.assertRaisesRegex(ValueError, "Missing or invalid decode_tokens_per_second"):
            decode_rate(zero_rate)

        # Violation B: extrapolating completion_tokens / ttft_seconds (10.0 tok/s) as decode rate on 1-frame response
        ttft_extrapolated = {**valid_single_frame, "decode_tokens_per_second": 10.0}
        with self.assertRaisesRegex(ValueError, "8f95cdb violation"):
            audit_streaming_receipt_invariants(ttft_extrapolated, "ttft_extrapolated")

        # Violation C: null decode rate when decode_seconds > 0
        hidden_rate = {
            **valid_single_frame,
            "first_frame_tokens": 1,
            "token_frames": 3,
            "decode_seconds": 0.5,
            "time_to_last_token_seconds": 0.9,
            "decode_tokens_per_second": None,
        }
        with self.assertRaisesRegex(ValueError, "measurable stream requires positive"):
            audit_streaming_receipt_invariants(hidden_rate, "hidden_rate")
        with self.assertRaisesRegex(ValueError, "zero observed decode span"):
            decode_rate(hidden_rate)

        # Violation D: inventing overlap rates when overlap_seconds == 0
        fake_overlap = {
            "overlap_seconds": 0,
            "overlap_tokens": [0, 0],
            "overlap_decode_tokens_per_second": [0.0, 0.0],
        }
        with self.assertRaisesRegex(ValueError, "8f95cdb violation"):
            audit_streaming_receipt_invariants(fake_overlap, "fake_overlap")

        # Violation E: inventing 0.0 median when replay_decode_rate_samples == 0
        fake_median = {
            "cold": valid_single_frame,
            "replays": [{**valid_single_frame, "cached_tokens": 283}],
            "replay_decode_rate_samples": 0,
            "replay_median_decode_tokens_per_second": 0.0,
        }
        with self.assertRaisesRegex(ValueError, "8f95cdb violation"):
            audit_streaming_receipt_invariants(fake_median, "fake_median")

        # Violation F: reporting throughput on an incomplete/timed-out receipt
        timed_out_with_rate = {
            "complete_throughput_receipt": False,
            "decode_tokens_per_second": 42.0,
        }
        with self.assertRaisesRegex(ValueError, "incomplete receipt"):
            audit_streaming_receipt_invariants(timed_out_with_rate, "timed_out")


class FusedAwqGateLayoutAndDequantParityTests(unittest.TestCase):
    def test_wide_activation_1024_slot_bijection_and_bit_exact_roundtrip(self):
        for source in (0, 16, 32):
            seen = set()
            for idx in range(8 * 128):
                coord = pack_wide_slot(idx, 128, source=source, width=8)
                self.assertTrue(0 <= coord[0] < 8 and 0 <= coord[1] < 128)
                seen.add(coord)
            self.assertEqual(len(seen), 1024, f"SOURCE={source} is not a bijection on 8x128 tile")

            for rows in (1, 5, 6, 7, 8):
                k = 256
                # Include -0.0 (0x8000), subnormals (0x0001, 0x03ff), negative normals, max finite (0x7bff)
                special = (0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF)
                x_bits = [
                    [special[(r * 13 + c) % len(special)] ^ ((r * 37 + c) & 0x000F) for c in range(k)]
                    for r in range(rows)
                ]
                packed = pack_wide_rows_bits(x_bits, source=source, width=8)
                recovered = unpack_wide_rows_bits(packed, rows, k, source=source, width=8, verify_zero_padding=True)
                self.assertEqual(recovered, x_bits)
                if rows < 8:
                    # Corrupting a padded row slot must be caught
                    corrupted = list(packed)
                    for idx in range(len(corrupted)):
                        r_slot, _ = pack_wide_slot(idx, k, source=source, width=8)
                        if r_slot >= rows:
                            corrupted[idx] = 0x8000  # even -0.0 in zero-padded slot must fail!
                            break
                    with self.assertRaisesRegex(ValueError, "Non-zero padded"):
                        unpack_wide_rows_bits(corrupted, rows, k, source=source, width=8, verify_zero_padding=True)

    def test_gate8_stream_packed_out_exact_inverse_across_full_8704_columns(self):
        gate_out = 8704
        for rows in (5, 6, 7, 8):
            y_bits = [
                [((r + 1) * 4099 + c * 17) & 0x7BFF for c in range(gate_out)]
                for r in range(rows)
            ]
            expected_packed = pack_wide_rows_bits(y_bits, source=32, width=8)
            kernel_packed = [0] * (8 * gate_out)
            visited_addrs = set()
            for r in range(8):
                for c in range(gate_out):
                    addr = gate_stream_packed_out_address(r, c)
                    visited_addrs.add(addr)
                    kernel_packed[addr] = y_bits[r][c] if r < rows else 0
            self.assertEqual(len(visited_addrs), 8 * gate_out)
            self.assertEqual(kernel_packed, expected_packed)

    def test_gcn_ds_bpermute_and_ds_swizzle_lane_gather_equivalence(self):
        for lane in range(64):
            for quartet in range(8):
                bperm = gcn_ds_bpermute_source_lane(lane, quartet)
                swiz = gcn_ds_swizzle_source_lane(lane, quartet)
                self.assertEqual(bperm, swiz)
                # Source lane must stay in the same 32-lane half-wave with bits [3:2] == (quartet & 3)
                self.assertEqual(bperm // 32, lane // 32)
                self.assertEqual((bperm >> 2) & 3, quartet & 3)
                self.assertEqual(bperm & 3, lane & 3)

    def test_awq_0x6400_fp16_bias_trick_matches_numpy_and_torch_fp16_exhaustively(self):
        test_scales_bits = [
            0x2000,  # 2^-7
            0x2800,  # 2^-5 (1/32)
            0x2C00,  # 2^-4 (1/16)
            0x3000,  # 2^-3 (1/8)
            0x3400,  # 2^-2 (1/4)
            0x3C00,  # 1.0
            0x28D7,  # non-dyadic positive FP16 scale
            0x35B3,  # non-dyadic positive FP16 scale
            0xAC00,  # negative dyadic FP16 scale (-1/16)
            0xB1A7,  # negative non-dyadic FP16 scale
            0x0400,  # smallest positive normal FP16 (2^-14)
        ]
        for s_bits in test_scales_bits:
            for zero in range(16):
                meta = encode_awq_metadata(s_bits, zero)
                for code in range(16):
                    ref_bits = dequant_awq_nibble_fp16_bits(code, meta)
                    self.assertEqual(AWQ_FP16_BIAS_HALF | code, float_to_fp16_bits(1024.0 + code))
                    if HAS_NUMPY:
                        import numpy as np

                        c_f16 = np.array([AWQ_FP16_BIAS_HALF | code], dtype=np.uint16).view(np.float16)[0]
                        z_f16 = np.array([AWQ_FP16_BIAS_HALF | zero], dtype=np.uint16).view(np.float16)[0]
                        s_f16 = np.array([s_bits], dtype=np.uint16).view(np.float16)[0]
                        np_out = np.float16(np.float16(c_f16 - z_f16) * s_f16)
                        np_bits = int(np.array([np_out], dtype=np.float16).view(np.uint16)[0])
                        self.assertEqual(ref_bits, np_bits)
                    if HAS_TORCH:
                        import torch

                        c_t = torch.tensor([AWQ_FP16_BIAS_HALF | code], dtype=torch.uint16).view(torch.float16)
                        z_t = torch.tensor([AWQ_FP16_BIAS_HALF | zero], dtype=torch.uint16).view(torch.float16)
                        s_t = torch.tensor([s_bits], dtype=torch.uint16).view(torch.float16)
                        t_out = ((c_t - z_t) * s_t).view(torch.uint16).item()
                        self.assertEqual(ref_bits, int(t_out))

    def test_codepair_permutation_order3_and_triton_paired_dequant_parity(self):
        words = fixture_words()
        self.assertGreaterEqual(len(words), 4228)
        non_idempotent_count = 0
        for word in words:
            paired = pair_word_codes(word)
            self.assertEqual(paired, pair_reference(word))
            self.assertEqual(paired, pair_bitops(word))
            seq = unpack_unpaired_word_codes(word)
            self.assertEqual(seq, consumer_codes(word, False))
            self.assertEqual(unpack_halfpair_word_codes(paired), seq)
            self.assertEqual(consumer_codes(paired, True), seq)
            self.assertEqual(triton_dequant_paired_word_codes(paired), seq)
            twice = pair_word_codes(paired)
            thrice = pair_word_codes(twice)
            self.assertEqual(thrice, word, "pair_codes permutation must have order dividing 3")
            if twice != paired:
                non_idempotent_count += 1
        self.assertGreater(non_idempotent_count, 4000)

    @unittest.skipUnless(HAS_NUMPY, "NumPy required for fast 7x8704x5120 array diagnostic")
    def test_reproduce_960_signed_zero_analytical_diagnostic_from_gpu_receipt(self):
        import numpy as np

        k, n, rows = 8704, 5120, 7
        receipt = json.loads((REPO_ROOT / "results" / "awq-codepair-independent-gpu.json").read_text(encoding="utf-8-sig"))
        diag = receipt["initial_failure"]["diagnostic"]

        x = (((np.arange(rows * k, dtype=np.int64) % 11) - 5) / 8.0).astype(np.float16).reshape(rows, k)
        codes = (np.arange(n, dtype=np.int64) % 16).astype(np.float32)
        row_sums = x.astype(np.float32).sum(axis=1, keepdims=True)

        # Factored analytical formula before +0.0 zero-column normalization
        unfixed = (row_sums * codes * np.float32(0.125)).astype(np.float16)
        # Hardware MFMA accumulates from +0.0f: 0.0f + sum(x_i * 0.0f) == +0.0f
        hw_zero_norm = unfixed.copy()
        hw_zero_norm[:, codes == 0] = np.float16(0.0)

        unfixed_bits = unfixed.view(np.uint16)
        hw_bits = hw_zero_norm.view(np.uint16)
        bit_diffs = unfixed_bits != hw_bits
        numer_diffs = unfixed != hw_zero_norm
        zero_sign_only = bit_diffs & (unfixed == 0) & (hw_zero_norm == 0)

        self.assertEqual(int(bit_diffs.sum()), diag["bitdiff_count"])
        self.assertEqual(int(numer_diffs.sum()), diag["numerdiff_count"])
        self.assertEqual(int(zero_sign_only.sum()), diag["zero_sign_only_count"])
        ex = diag["example"]
        self.assertEqual(f"0x{int(hw_bits[ex['row'], ex['col']]):04x}", ex["actual_bits"])
        self.assertEqual(f"0x{int(unfixed_bits[ex['row'], ex['col']]):04x}", ex["expected_bits"])

    def test_fused_gate_heterogeneous_within_group_layouts_and_dense_cpu_parity(self):
        # Non-uniform within-group 4-bit weights varying across EVERY (k, side, col) coordinate!
        k, n = 256, 128
        codes = [
            [[(kc * 11 + 5 * side + 3 * col + (kc // 16)) % 16 for col in range(n)] for side in range(2)]
            for kc in range(k)
        ]
        scale_table = (0x2800, 0x2C00, 0x3000, 0x29A0)  # includes non-dyadic FP16 scale 0x29A0
        meta = [
            [
                [
                    encode_awq_metadata(scale_table[(g + side + col) % len(scale_table)], (7 * g + 3 * side + col) % 16)
                    for col in range(n)
                ]
                for side in range(2)
            ]
            for g in range(k // 128)
        ]

        layouts = {}
        for layout_name in ("tile_major", "group_major", "embedded_272"):
            w_words, m_words = pack_gate_layout(codes, meta, layout=layout_name)
            unpacked_codes, unpacked_meta = unpack_gate_layout(w_words, m_words, k=k, n=n, layout=layout_name)
            self.assertEqual(unpacked_codes, codes)
            self.assertEqual(unpacked_meta, meta)
            layouts[layout_name] = (w_words, m_words)

        for rows in (6, 7, 8):
            x_bits = [
                [float_to_fp16_bits(((r * 97 + c * 7) % 19 - 9) / 32.0) for c in range(k)]
                for r in range(rows)
            ]
            packed_x = pack_wide_rows_bits(x_bits, source=0, width=8)
            dense_hip_ref = reference_gate_dense_bits(x_bits, codes, meta, fp64_silu=False)
            dense_fp64_ref = reference_gate_dense_bits(x_bits, codes, meta, fp64_silu=True)

            out_v0 = simulate_gate_kernel_bits(
                packed_x, *layouts["tile_major"], k=k, n=n, rows=rows, variant=0, layout="tile_major"
            )
            out_v1 = simulate_gate_kernel_bits(
                packed_x, *layouts["group_major"], k=k, n=n, rows=rows, variant=1, layout="group_major"
            )
            out_v2 = simulate_gate_kernel_bits(
                packed_x, *layouts["tile_major"], k=k, n=n, rows=rows, variant=2, layout="tile_major"
            )
            out_emb = simulate_gate_kernel_bits(
                packed_x, *layouts["embedded_272"], k=k, n=n, rows=rows, variant=0, layout="embedded_272"
            )
            out_packed = simulate_gate_kernel_bits(
                packed_x, *layouts["tile_major"], k=k, n=n, rows=rows, variant=0, layout="tile_major", packed_out=True
            )

            # Bit-for-bit equality across all 4 hardware packet/metadata layouts and dense reference
            self.assertEqual(out_v0, dense_hip_ref)
            self.assertEqual(out_v1, out_v0)
            self.assertEqual(out_v2, out_v0)
            self.assertEqual(out_emb, out_v0)
            # Zero-padded tail rows (rows..8) must be strictly +0.0 (0x0000)
            for pad_r in range(rows, 8):
                self.assertEqual(out_v0[pad_r], [0] * n)

            # Unpacking PackedOut must recover active rows bit-for-bit and enforce zero padding
            unpacked_stream = unpack_wide_rows_bits(out_packed, rows, n, source=32, width=8, verify_zero_padding=True)
            self.assertEqual(unpacked_stream, dense_hip_ref[:rows])

            # Compare HIP exp2f SiLU vs FP64 sigmoid reference (must be <= 1 FP16 ULP everywhere)
            max_ulp = max(
                fp16_ulp_distance(out_v0[r][c], dense_fp64_ref[r][c])
                for r in range(rows)
                for c in range(n)
            )
            self.assertLessEqual(max_ulp, 1)

            if HAS_TORCH:
                import torch

                # Cross-check dense dequantized projection against PyTorch FP16/FP32 tensors
                x_t = torch.tensor(x_bits, dtype=torch.uint16).view(torch.float16).float()
                w_deq = torch.empty((k, 2, n), dtype=torch.float32)
                for g in range(k // 128):
                    for side in range(2):
                        for col in range(n):
                            m32 = meta[g][side][col]
                            lut = [fp16_bits_to_float(dequant_awq_nibble_fp16_bits(c, m32)) for c in range(16)]
                            for off in range(128):
                                kc = g * 128 + off
                                w_deq[kc, side, col] = lut[codes[kc][side][col]]
                proj_t = (x_t @ w_deq.reshape(k, 2 * n)).to(torch.float16).reshape(rows, 2, n)
                gate_t, up_t = proj_t[:, 0, :], proj_t[:, 1, :]
                ref_t = (gate_t.double() * torch.sigmoid(gate_t.double()) * up_t.double()).to(torch.float16)
                ref_t_bits = ref_t.view(torch.uint16).tolist()
                torch_max_ulp = max(
                    fp16_ulp_distance(out_v0[r][c], ref_t_bits[r][c])
                    for r in range(rows)
                    for c in range(n)
                )
                self.assertLessEqual(torch_max_ulp, 1)

    @unittest.skipUnless(HAS_TORCH, "PyTorch installed; verifying full 8x5120x8704 gate8_smoke & 128x32 smoke fixtures")
    def test_full_scale_gate8_smoke_5120x8704_and_projection_smoke_fixtures_on_cpu(self):
        import torch

        # 1. Exact full-scale 8 x 5120 x 8704 analytical fixture from mi210_longctx/gate8_smoke.py
        k, n, g = 5120, 8704, 128
        groups = torch.arange(k // g)[:, None, None]
        sides = torch.arange(2)[None, :, None]
        columns = torch.arange(n)[None, None, :]
        codes = (groups + 3 * sides + columns) % 16
        zero = (3 * groups + sides + 5 * columns) % 16
        shift = (groups + sides + columns) % 3
        metadata = (((0x6400 + zero) << 16) | (0x2800 + shift * 0x0400)).to(torch.int32)

        # Verify bit-exact 0x6400 dequantization matches gate8_smoke.py analytical formula across all 696,320 groups
        scale_bits = (metadata & 0xFFFF).to(torch.uint16).view(torch.float16)
        zero_bits = ((metadata >> 16) & 0xFFFF).to(torch.uint16).view(torch.float16)
        code_bits = (0x6400 + codes).to(torch.uint16).view(torch.float16)
        hw_dequant = ((code_bits - zero_bits) * scale_bits).float()
        analytical_effective = (codes - zero).float() * (2.0 ** (shift.float() - 5))
        self.assertTrue(torch.equal(hw_dequant, analytical_effective))

        x = ((torch.arange(8 * k) % 11 - 5) / 32).to(torch.float16).reshape(8, k)
        sums = x.float().reshape(8, k // g, g).sum(dim=2)
        projections = (sums @ hw_dequant.reshape(k // g, 2 * n)).to(torch.float16).reshape(8, 2, n)
        gate_h, up_h = projections.unbind(dim=1)
        expected_fp64 = (gate_h.double() * torch.sigmoid(gate_h.double()) * up_h.double()).to(torch.float16)

        # Compare HIP exp2f SiLU formula against expected_fp64 across all 8 * 8704 = 69,632 outputs
        gate_f32 = gate_h.float()
        up_f32 = up_h.float()
        log2e = torch.tensor(float.fromhex("0x1.715476p+0"), dtype=torch.float32)
        hip_silu = ((gate_f32 * (1.0 / (1.0 + torch.exp2(-gate_f32 * log2e)))) * up_f32).to(torch.float16)

        exp_bits = expected_fp64.view(torch.uint16).tolist()
        hip_bits = hip_silu.view(torch.uint16).tolist()
        max_ulp = max(
            fp16_ulp_distance(hip_bits[r][c], exp_bits[r][c])
            for r in range(8)
            for c in range(n)
        )
        # Matches results/awq-gate8-independent-gpu.json: max_fp16_ulp_from_cpu == 0!
        self.assertEqual(max_ulp, 0)

        # 2. Exact 6/7-row x 128 x 32 fixture from mi210_longctx/smoke.py across SOURCE=16 (1 split) and SOURCE=32 (2 splits)
        ks, ns = 128, 32
        p_codes = torch.arange(ns, dtype=torch.int32) % 14 + 1
        p_meta = encode_awq_metadata(0x3C00, 0)  # scale=1.0, zero=0 -> 0x64003c00
        self.assertEqual(p_meta, 0x64003C00)
        deq_cols = [fp16_bits_to_float(dequant_awq_nibble_fp16_bits(int(c), p_meta)) for c in p_codes.tolist()]
        self.assertEqual(deq_cols, [float(c) for c in p_codes.tolist()])
        for rows in (6, 7):
            act = (((torch.arange(rows * ks) % 11) - 5) / 8).to(torch.float16).view(rows, ks)
            expected = (act.float().sum(dim=1, keepdim=True) * p_codes).to(torch.float16)
            act_bits = act.view(torch.uint16).tolist()
            for splits, instruction in ((1, 16), (2, 32)):
                packed = pack_wide_rows_bits(act_bits, source=instruction, width=8)
                unpacked = unpack_wide_rows_bits(packed, rows, ks, source=instruction, width=8, verify_zero_padding=True)
                self.assertEqual(unpacked, act_bits)
                # Simulate 1-split vs 2-split FP32 accumulation
                for r in range(rows):
                    for col in range(ns):
                        w = deq_cols[col]
                        if splits == 1:
                            s = 0.0
                            for idx in range(ks):
                                s = f32(s + fp16_bits_to_float(unpacked[r][idx]) * w)
                        else:
                            s0, s1 = 0.0, 0.0
                            for idx in range(64):
                                s0 = f32(s0 + fp16_bits_to_float(unpacked[r][idx]) * w)
                                s1 = f32(s1 + fp16_bits_to_float(unpacked[r][64 + idx]) * w)
                            s = f32(s0 + s1)
                        self.assertEqual(float_to_fp16_bits(s), int(expected[r, col].view(torch.uint16).item()))


class CliReceiptValidatorPerformanceAndExitCodeTests(unittest.TestCase):
    def test_module_and_script_cli_validate_under_two_seconds(self):
        for cmd in (
            [sys.executable, "-m", "mi210_longctx.verify_receipts", "--json"],
            [sys.executable, str(REPO_ROOT / "scripts" / "verify_receipts.py")],
        ):
            with self.subTest(cmd=cmd[1:]):
                t0 = perf_counter()
                proc = subprocess.run(
                    cmd,
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                elapsed = perf_counter() - t0
                self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
                self.assertLess(elapsed, 2.0, f"Validator CLI exceeded 2s budget ({elapsed:.3f}s)")
                if "--json" in cmd:
                    payload = json.loads(proc.stdout)
                    self.assertTrue(payload["ok"])
                    self.assertGreaterEqual(payload["receipts_verified"], 37)
                    self.assertLess(payload["elapsed_ms"], 2000.0)
                else:
                    self.assertIn("PASS:", proc.stdout)

    def test_cli_audits_external_short_streaming_receipt_and_rejects_invented_zero_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            good_path = Path(tmp) / "short-good.json"
            bad_path = Path(tmp) / "short-bad.json"
            good_receipt = {
                "prompt_tokens": 64,
                "max_new_tokens": 8,
                "cold": {
                    "prompt_tokens": 64,
                    "cached_tokens": 0,
                    "completion_tokens": 3,
                    "first_frame_tokens": 3,
                    "token_frames": 1,
                    "ttft_seconds": 0.12,
                    "time_to_last_token_seconds": 0.12,
                    "decode_seconds": 0.0,
                    "decode_tokens_per_second": None,
                    "request_tokens_per_second": 25.0,
                    "finish_reason": {"type": "stop"},
                },
                "replays": [],
                "replay_decode_rate_samples": 0,
                "replay_median_decode_tokens_per_second": None,
            }
            good_path.write_text(json.dumps(good_receipt), encoding="utf-8")

            bad_receipt = copy.deepcopy(good_receipt)
            bad_receipt["cold"]["decode_tokens_per_second"] = 0.0
            bad_path.write_text(json.dumps(bad_receipt), encoding="utf-8")

            ok_proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "verify_receipts.py"), "--receipt", str(good_path), "--json"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
            self.assertEqual(json.loads(ok_proc.stdout)["extra_receipts_verified"], 1)

            bad_proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "verify_receipts.py"), "--receipt", str(bad_path)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(bad_proc.returncode, 1)
            self.assertIn("8f95cdb violation", bad_proc.stderr)


if __name__ == "__main__":
    unittest.main()
