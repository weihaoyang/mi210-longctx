"""Fast (< 2s) CPU validator for MI210 long-context portfolio receipts, README claims, and AWQ layout math.

Run on any CPU laptop with Python 3.10+ (stdlib only):
    python -m mi210_longctx.verify_receipts
    python scripts/verify_receipts.py
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter
from typing import Any

from .awq_reference import (
    AWQ_FP16_BIAS_HALF,
    dequant_awq_nibble_fp16_bits,
    encode_awq_metadata,
    float_to_fp16_bits,
    fp16_bits_to_float,
    gate_stream_packed_out_address,
    gcn_ds_bpermute_source_lane,
    gcn_ds_swizzle_source_lane,
    pack_gate_layout,
    pack_wide_rows_bits,
    pair_word_codes,
    reference_gate_dense_bits,
    simulate_gate_kernel_bits,
    triton_dequant_paired_word_codes,
    unpack_gate_layout,
    unpack_halfpair_word_codes,
    unpack_unpaired_word_codes,
    unpack_wide_rows_bits,
)
from .dialogue_speed import completed_normally

MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256_lf(path: Path) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _load_json_strict(path: Path) -> Any:
    def reject_nonfinite(constant: str) -> Any:
        raise ValueError(f"{path}: non-finite JSON constant {constant!r} is forbidden")

    text = path.read_text(encoding="utf-8-sig")
    data = json.loads(text, parse_constant=reject_nonfinite)
    _require(bool(data), f"{path}: receipt payload cannot be empty")
    return data


def verify_markdown_links(root: Path) -> int:
    """Ensure every local relative link in portfolio Markdown documents resolves on disk."""
    md_files = [
        root / "README.md",
        root / "README.zh-CN.md",
        root / "integration" / "README.md",
        *sorted((root / "docs").glob("*.md")),
    ]
    checked = 0
    for md in md_files:
        _require(md.is_file(), f"Missing documentation file: {md}")
        text = md.read_text(encoding="utf-8-sig")
        for match in MARKDOWN_LINK_RE.finditer(text):
            raw_target = match.group(1).strip().split()[0]
            if raw_target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            rel = raw_target.split("#", 1)[0]
            if not rel:
                continue
            resolved = (md.parent / rel).resolve()
            _require(resolved.exists(), f"{md.relative_to(root)}: broken relative link {raw_target!r}")
            checked += 1
        for match in re.finditer(r'<img\s+[^>]*src="([^"]+)"', text):
            src = match.group(1)
            if not src.startswith(("http://", "https://")):
                _require((md.parent / src).resolve().is_file(), f"{md.relative_to(root)}: missing image {src!r}")
                checked += 1
    return checked


def audit_streaming_receipt_invariants(payload: Any, label: str) -> int:
    """Enforce the 8f95cdb short-streaming invariant & anti-fabrication rules on a receipt payload.

    Invariants enforced:
      1. Any request row with `token_frames`, `first_frame_tokens`, or `decode_seconds` must never
         invent `decode_tokens_per_second` (neither `0` nor `completion_tokens / ttft_seconds`)
         when `decode_seconds == 0`, `token_frames == 1`, or `first_frame_tokens == completion_tokens`.
         Its `decode_tokens_per_second` MUST be `None`, while hashes and request latencies remain valid.
      2. When `decode_seconds > 0`, `token_frames` must be `>= 2`, `completion_tokens > first_frame_tokens`,
         and `decode_tokens_per_second` must match `(completion_tokens - first_frame_tokens) / decode_seconds`.
      3. Single-stream receipts reporting `replay_decode_rate_samples` / `replay_median_decode_tokens_per_second`
         must compute them strictly over measurable (`is not None`) warm replays (`None` if 0 samples).
      4. Concurrent batch phases with `overlap_seconds == 0` must have `overlap_decode_tokens_per_second == []`
         and `overlap_tokens` in `(None, [])` (never zero-filled or extrapolated per-stream rates).
      5. Incomplete / timed-out phases (`complete_throughput_receipt is False`) must not report decode rates.
    """
    inspected = 0

    def walk(node: Any, path: str) -> None:
        nonlocal inspected
        if isinstance(node, list):
            for idx, item in enumerate(node):
                walk(item, f"{path}[{idx}]")
            return
        if not isinstance(node, dict):
            return

        if node.get("complete_throughput_receipt") is False:
            _require(
                "decode_tokens_per_second" not in node and "request_tokens_per_second" not in node,
                f"{label}{path}: incomplete receipt must not report throughput rates",
            )
            inspected += 1

        # Streaming request row emitted by dialogue_speed / replay_compare / verify_dialogue
        if "completion_tokens" in node and ("decode_seconds" in node or "token_frames" in node or "first_frame_tokens" in node):
            inspected += 1
            comp = node["completion_tokens"]
            first = node.get("first_frame_tokens")
            frames = node.get("token_frames")
            sec = node.get("decode_seconds")
            rate = node.get("decode_tokens_per_second")
            reason = node.get("finish_reason")

            _require(type(comp) is int and comp > 0, f"{label}{path}: completion_tokens must be a positive int")
            if reason is not None:
                _require(completed_normally(reason), f"{label}{path}: abnormal finish_reason {reason!r}")
            if first is not None:
                _require(type(first) is int and 0 < first <= comp, f"{label}{path}: invalid first_frame_tokens={first!r}")
            if frames is not None:
                _require(type(frames) is int and frames >= 1, f"{label}{path}: invalid token_frames={frames!r}")
                if first is not None:
                    _require(
                        (frames == 1) == (first == comp) and frames <= 1 + comp - first,
                        f"{label}{path}: token_frames={frames} contradicts first_frame_tokens={first}, completion_tokens={comp}",
                    )

            unmeasurable = (sec == 0) or (frames == 1) or (first is not None and first == comp)
            if unmeasurable:
                _require(
                    rate is None,
                    f"{label}{path}: 8f95cdb violation — short/single-frame or tied-timestamp stream "
                    f"(token_frames={frames!r}, decode_seconds={sec!r}) invented decode_tokens_per_second={rate!r} instead of null",
                )
                if sec is not None:
                    _require(
                        type(sec) in (int, float) and sec == 0,
                        f"{label}{path}: single-frame stream must have decode_seconds == 0, got {sec!r}",
                    )
                if "ttft_seconds" in node and "time_to_last_token_seconds" in node and frames == 1:
                    _require(
                        math.isclose(node["ttft_seconds"], node["time_to_last_token_seconds"], rel_tol=1e-9, abs_tol=1e-12),
                        f"{label}{path}: single-frame stream ttft_seconds != time_to_last_token_seconds",
                    )
            else:
                _require(
                    type(rate) in (int, float) and math.isfinite(rate) and rate > 0,
                    f"{label}{path}: measurable stream requires positive decode_tokens_per_second, got {rate!r}",
                )
                if sec is not None and first is not None:
                    _require(
                        type(sec) in (int, float) and sec > 0 and math.isclose(rate, (comp - first) / sec, rel_tol=1e-6),
                        f"{label}{path}: decode_tokens_per_second={rate} != ({comp} - {first}) / {sec}",
                    )

        # Single-stream warm-replay median summary in dialogue_speed.measure
        if "replays" in node and isinstance(node["replays"], list) and (
            "replay_decode_rate_samples" in node or "replay_median_decode_tokens_per_second" in node
        ):
            inspected += 1
            measurable = [
                r["decode_tokens_per_second"]
                for r in node["replays"]
                if isinstance(r, dict) and r.get("decode_tokens_per_second") is not None
            ]
            _require(
                node.get("replay_decode_rate_samples") == len(measurable),
                f"{label}{path}: replay_decode_rate_samples={node.get('replay_decode_rate_samples')} != {len(measurable)}",
            )
            expected_med = median(measurable) if measurable else None
            actual_med = node.get("replay_median_decode_tokens_per_second")
            if expected_med is None:
                _require(
                    actual_med is None,
                    f"{label}{path}: 8f95cdb violation — invented replay median {actual_med!r} with 0 measurable samples",
                )
            else:
                _require(
                    type(actual_med) in (int, float) and math.isclose(actual_med, expected_med, rel_tol=1e-6),
                    f"{label}{path}: replay_median_decode_tokens_per_second={actual_med!r} != {expected_med!r}",
                )

        # Concurrent batch overlap window
        if "overlap_seconds" in node and (
            "overlap_decode_tokens_per_second" in node or "overlap_tokens_per_second_by_request" in node
        ):
            inspected += 1
            ov_sec = node["overlap_seconds"]
            _require(type(ov_sec) in (int, float) and math.isfinite(ov_sec) and ov_sec >= 0, f"{label}{path}: invalid overlap_seconds")
            rates_key = (
                "overlap_decode_tokens_per_second"
                if "overlap_decode_tokens_per_second" in node
                else "overlap_tokens_per_second_by_request"
            )
            ov_rates = node[rates_key]
            ov_tokens = node.get("overlap_tokens")
            if ov_sec == 0:
                _require(
                    ov_rates == [] and ov_tokens in (None, []),
                    f"{label}{path}: 8f95cdb violation — zero overlap window invented overlap rates/tokens",
                )
            else:
                _require(
                    isinstance(ov_rates, list) and len(ov_rates) > 0 and all(type(x) in (int, float) and x >= 0 for x in ov_rates),
                    f"{label}{path}: positive overlap_seconds requires non-empty overlap rates",
                )
                if ov_tokens is not None:
                    _require(len(ov_tokens) == len(ov_rates), f"{label}{path}: overlap_tokens length mismatch")
                    for tok, rt in zip(ov_tokens, ov_rates):
                        _require(
                            type(tok) is int and tok >= 0 and math.isclose(rt, tok / ov_sec, rel_tol=1e-6),
                            f"{label}{path}: overlap rate {rt} != {tok} / {ov_sec}",
                        )

        for key, child in node.items():
            walk(child, f"{path}.{key}")

    walk(payload, "")
    return inspected


def verify_source_and_binary_hashes(root: Path, receipts: dict[str, Any]) -> int:
    """Verify LF-normalized SHA-256 provenance pins and cross-receipt binary digests."""
    checked = 0
    nb = receipts["native-build-reproduction.json"]
    for entry in nb["source_files"]:
        file_path = root / entry["path"]
        _require(file_path.is_file(), f"Missing pinned native source {entry['path']}")
        _require(
            _sha256_lf(file_path) == entry["sha256"],
            f"SHA-256 drift in {entry['path']}: receipt pins {entry['sha256']}",
        )
        checked += 1

    pq = receipts["public-quickstart-independent-gpu.json"]
    for rel_path, expected in pq["source_sha256"].items():
        file_path = root / rel_path
        _require(file_path.is_file(), f"Missing quickstart source {rel_path}")
        _require(_sha256_lf(file_path) == expected, f"SHA-256 drift in {rel_path}: receipt pins {expected}")
        checked += 1

    g8 = receipts["awq-gate8-independent-gpu.json"]
    for rel_path, key in (
        ("mi210_longctx/gate8_smoke.py", "oracle_sha256_lf"),
        ("native/gate8.hip", "gate8_hip_sha256"),
        ("mi210_longctx/layout.py", "layout_sha256"),
    ):
        _require(
            _sha256_lf(root / rel_path) == g8["source"][key],
            f"SHA-256 drift in {rel_path} vs awq-gate8-independent-gpu.json ({key})",
        )
        checked += 1

    cp_het = receipts["awq-codepair-heterogeneous-metadata.json"]
    _require(
        _sha256_lf(root / "mi210_longctx/codepair_smoke.py") == cp_het["source"]["oracle_sha256_lf"],
        "SHA-256 drift in mi210_longctx/codepair_smoke.py vs awq-codepair-heterogeneous-metadata.json",
    )
    checked += 1

    # Cross-receipt binary SHA-256 chain for libwide_awq_stream.so and libawq_codepair.so
    builds = {b["output"]: b for b in nb["builds"]}
    stream_sha = builds["libwide_awq_stream.so"]["sha256"]
    codepair_sha = builds["libawq_codepair.so"]["sha256"]
    _require(builds["libwide_awq_stream.so"]["matches_archived_runtime_binary"] is True, "Stream binary archive flag false")
    _require(builds["libawq_codepair.so"]["matches_archived_runtime_binary"] is True, "Codepair binary archive flag false")
    _require(nb["independent_build_script_repeated_same_sha256"] is True, "Repeated build SHA flag false")
    _require(
        nb["negative_control"]["full_elf_equal"] is False
        and nb["negative_control"]["host_text_equal"] is True
        and nb["negative_control"]["codepair_absolute_output_sha256"] != codepair_sha,
        "Invalid native build negative control",
    )
    for name in (
        "awq-codepair-independent-gpu.json",
        "awq-codepair-standalone-dispatch.json",
        "awq-codepair-heterogeneous-metadata.json",
    ):
        src = receipts[name]["source"]
        _require(src["libwide_awq_stream_so_sha256"] == stream_sha, f"{name}: libwide_awq_stream.so SHA mismatch")
        _require(src["libawq_codepair_so_sha256"] == codepair_sha, f"{name}: libawq_codepair.so SHA mismatch")
        checked += 2
    _require(
        receipts["inplace-awq-down.json"]["gpu_library_sha256"] == codepair_sha,
        "inplace-awq-down.json: gpu_library_sha256 does not match libawq_codepair.so",
    )
    checked += 1
    return checked


def verify_readme_and_doc_claims(root: Path, receipts: dict[str, Any]) -> int:
    """Trace every numeric claim in README.md, README.zh-CN.md, and summary tables to committed receipts."""
    readme_en = (root / "README.md").read_text(encoding="utf-8-sig")
    readme_zh = (root / "README.zh-CN.md").read_text(encoding="utf-8-sig")
    lifecycle_doc = (root / "docs" / "AWQ_CODEPAIR_LIFECYCLE.md").read_text(encoding="utf-8-sig")
    budget_doc = (root / "docs" / "NEAR_WINDOW_BUDGET.md").read_text(encoding="utf-8-sig")
    integ_doc = (root / "integration" / "README.md").read_text(encoding="utf-8-sig")

    claims_checked = 0

    def expect_text(doc_name: str, text: str, snippet: str) -> None:
        nonlocal claims_checked
        _require(snippet in text, f"{doc_name}: expected receipt-backed claim {snippet!r} not found")
        claims_checked += 1

    # 1. Single-stream real dialogue (results/real-dialogue-single.json)
    single = receipts["real-dialogue-single.json"]
    parity = single["output_parity_replay"]
    ctrl_cold = f"{parity['control_decode_tokens_per_second'][0]:.2f}"
    opt_cold = f"{parity['optimized_decode_tokens_per_second'][0]:.2f}"
    opt_warm = parity["optimized_decode_tokens_per_second"][1:]
    warm_lo, warm_hi = f"{min(opt_warm):.2f}", f"{max(opt_warm):.2f}"
    _require(single["prompt_tokens"] == 283 and single["context_capacity"] == 262144, "Single-stream metadata mismatch")
    _require(parity["bit_exact_phases"] == 4 and {"token_ids", "logprobs", "top5"} <= set(parity["matched_fields"]),
             "Single-stream parity fields mismatch")
    _require(single["near_full_window_acceptance"] is False, "283-token receipt cannot claim near-full-window acceptance")
    _require(single["optimized_after_prefill_fix"]["prefill_store"]["input_rows"] == [9, 283, 4096]
             and single["optimized_after_prefill_fix"]["prefill_store"]["checked_tensors"] == 30,
             "Prefill FP8 store receipt mismatch")

    for doc_name, txt, unit in (("README.md", readme_en, "tokens/s"), ("README.zh-CN.md", readme_zh, "token/s")):
        expect_text(doc_name, txt, f"**{opt_cold} {unit}**")
        expect_text(doc_name, txt, f"{ctrl_cold} {unit}")
        expect_text(doc_name, txt, f"{warm_lo}–{warm_hi} {unit}")
        expect_text(doc_name, txt, f"{single['prompt_tokens']}")
        expect_text(doc_name, txt, f"{single['context_capacity']:,}")
        expect_text(doc_name, txt, "4,096")

    # 2. Eight independent streams (results/real-dialogue-eight.json)
    eight = receipts["real-dialogue-eight.json"]
    in_lens = eight["before"][0]["input_tokens"]
    _require(min(in_lens) == 58 and max(in_lens) == 70 and len(in_lens) == 8, "Eight-stream input lengths mismatch")
    before_ov = [r for phase in eight["before"] for r in phase["overlap_decode_tokens_per_second"]]
    after_ov = [r for phase in eight["after"] for r in phase["overlap_decode_tokens_per_second"]]
    b_lo, b_hi = f"{min(before_ov):.2f}", f"{max(before_ov):.2f}"
    a_lo, a_hi = f"{min(after_ov):.2f}", f"{max(after_ov):.2f}"
    ttft_b = eight["before"][0]["ttft_seconds"]
    ttft_a = eight["after"][0]["ttft_seconds"]
    tb_lo, tb_hi = f"{min(ttft_b):.2f}", f"{max(ttft_b):.2f}"
    ta_lo, ta_hi = f"{min(ttft_a):.2f}", f"{max(ttft_a):.2f}"
    _require(
        eight["comparison_pairs"] == 32
        and eight["matching_pairs_by_field"]["output_ids"] == 5
        and eight["matching_pairs_by_field"]["logprobs"] == 0
        and eight["matching_pairs_by_field"]["top5"] == 0
        and eight["output_parity_passed"] is False
        and eight["near_255k_acceptance_covered"] is False,
        "Eight-stream parity metadata mismatch",
    )
    for doc_name, txt, unit in (("README.md", readme_en, "tokens/s"), ("README.zh-CN.md", readme_zh, "token/s")):
        expect_text(doc_name, txt, f"{b_lo}–{b_hi} {unit}")
        expect_text(doc_name, txt, f"**{a_lo}–{a_hi} {unit}**")
        expect_text(doc_name, txt, f"{min(in_lens)}–{max(in_lens)}")
        expect_text(doc_name, txt, f"{tb_lo}–{tb_hi} s")
        expect_text(doc_name, txt, f"{ta_lo}–{ta_hi} s")

    # 3. Communication-only A/B RCCL vs XGMI (results/batch-verify-tp2-real-dialogues.json)
    xgmi = receipts["batch-verify-tp2-real-dialogues.json"]
    for group_key in ("rccl", "staged_tp2"):
        for phase in xgmi[group_key]:
            calc_med = median(phase["overlap_tokens_per_second_by_request"])
            _require(
                math.isclose(calc_med, phase["median_overlap_tokens_per_second"], abs_tol=1e-4),
                f"batch-verify-tp2-real-dialogues.json ({group_key}): reported median disagrees with per-request samples",
            )
    rccl_first3 = [p["median_overlap_tokens_per_second"] for p in xgmi["rccl"][:3]]
    xgmi_first3 = [p["median_overlap_tokens_per_second"] for p in xgmi["staged_tp2"][:3]]
    xgmi_all4 = [p["median_overlap_tokens_per_second"] for p in xgmi["staged_tp2"]]
    _require(xgmi["rccl"][3]["median_overlap_tokens_per_second"] < min(rccl_first3),
             "Fourth slower RCCL round must be preserved")
    r_lo, r_hi = f"{min(rccl_first3):.2f}", f"{max(rccl_first3):.2f}"
    x_lo, x_hi = f"{min(xgmi_first3):.2f}", f"{max(xgmi_first3):.2f}"
    _require((f"{min(xgmi_all4):.2f}", f"{max(xgmi_all4):.2f}") == (x_lo, x_hi), "XGMI 4-round range mismatch")
    for field in ("output_ids", "logprobs", "top5"):
        _require(sum(p[field] for p in xgmi["match_counts_of_eight_by_phase"]) == 32, f"XGMI {field} match sum != 32")
    _require(
        xgmi["control_self_repeat_matches"]["cold"]["logprobs"] == 6
        and xgmi["candidate_self_repeat_matches"]["cold"]["logprobs"] == 6
        and xgmi["near_255k_acceptance_covered"] is False,
        "XGMI cold self-repeat match count mismatch",
    )
    for doc_name, txt, unit in (("README.md", readme_en, "tokens/s"), ("README.zh-CN.md", readme_zh, "token/s")):
        expect_text(doc_name, txt, f"{r_lo}–{r_hi} {unit}")
        expect_text(doc_name, txt, f"**{x_lo}–{x_hi} {unit}**")

    rccl_dur3 = [p["overlap_seconds"] for p in xgmi["rccl"][:3]]
    xgmi_dur3 = [p["overlap_seconds"] for p in xgmi["staged_tp2"][:3]]
    expect_text("integration/README.md", integ_doc, f"{min(rccl_dur3):.2f}–{max(rccl_dur3):.2f} s")
    expect_text("integration/README.md", integ_doc, f"{min(xgmi_dur3):.2f}–{max(xgmi_dur3):.2f} s")

    # 4. 255K-prefix attention & QK/PV fusion negative control
    pv = receipts["single-pv-byte-permute.json"]
    _require("255106" in pv["scope"] and pv["operator_cases"] == 240 and pv["divergent_cases"] == 0,
             "single-pv-byte-permute.json metadata mismatch")
    incumbent_ms = [row["paired_milliseconds"][0] for row in pv["best_by_device_nodes_and_decoder"]]
    pv_lo, pv_hi = f"{min(incumbent_ms):.2f}", f"{max(incumbent_ms):.2f}"
    expect_text("README.md", readme_en, f"**{pv_lo}–{pv_hi} ms/layer**")
    expect_text("README.zh-CN.md", readme_zh, f"**{pv_lo}–{pv_hi} ms/层**")

    fusion = receipts["single-qk-pv-fusion.json"]
    _require(fusion["cases"] == 96 and fusion["divergent_cases"] == 0 and fusion["serving_dispatch_enabled"] is False,
             "single-qk-pv-fusion.json metadata mismatch")
    fastest_fused = [r["median_ms"][1] for r in fusion["rows"] if r["mode"] == [2, 128, 2]]
    f_lo, f_hi = f"{min(fastest_fused):.2f}", f"{max(fastest_fused):.2f}"
    for doc_name, txt in (("README.md", readme_en), ("README.zh-CN.md", readme_zh), ("integration/README.md", integ_doc)):
        expect_text(doc_name, txt, f"{f_lo}–{f_hi} ms")

    # 5. Operators, GDN, TP2 AR, Graph capture reset
    ops = receipts["operators.json"]
    prev_7 = f"{ops['details']['7']['previous_four_and_wide_awq_weighted_ms'][1]:.2f}"
    new_7 = f"{ops['details']['7']['striped_four_and_wide_awq_weighted_ms'][1]:.2f}"
    expect_text("README.md", readme_en, f"from {prev_7} to {new_7} ms")
    expect_text("README.zh-CN.md", readme_zh, f"{prev_7} 降到 {new_7} ms")

    gdn = receipts["compact-gdn-and-pv.json"]["batched_gdn"]
    _require(gdn["batch"] == 8 and gdn["layers"] == 48 and gdn["net_scratch_saved_gib_per_card"] == 1.94,
             "compact-gdn-and-pv.json GDN scratch claim mismatch")
    for doc_name, txt in (("README.md", readme_en), ("README.zh-CN.md", readme_zh)):
        expect_text(doc_name, txt, f"{gdn['net_scratch_saved_gib_per_card']:.2f} GiB")

    ar = receipts["batch-verify-tp2-ar.json"]["results"]
    rows56 = [r for r in ar if r["rows"] == 56]
    _require(len(rows56) == 2 and all(r["bit_mismatches"] == 0 for r in ar), "batch-verify-tp2-ar.json mismatch")
    rccl_56 = [r["median_microseconds"]["rccl"] for r in rows56]
    staged_56 = [r["median_microseconds"]["staged"] for r in rows56]
    expect_text("README.md", readme_en, f"from about {round(median(rccl_56))} to {round(median(staged_56))} µs")
    expect_text("README.zh-CN.md", readme_zh, f"{round(median(rccl_56))} 降到 {round(median(staged_56))} µs")
    expect_text("integration/README.md", integ_doc, f"{min(rccl_56):.2f}–{max(rccl_56):.2f} μs")
    expect_text("integration/README.md", integ_doc, f"{min(staged_56):.2f}–{max(staged_56):.2f} μs")

    greset = receipts["graph-capture-reset.json"]
    _require(
        len(greset) == 2
        and all(r["capture_length"] == 1 and r["replay_length"] == 254979 and r["fixed_wrong_fp16"] == 0 for r in greset),
        "graph-capture-reset.json claim mismatch",
    )
    for doc_name, txt in (("README.md", readme_en), ("README.zh-CN.md", readme_zh)):
        expect_text(doc_name, txt, "254,979")

    # 6. Independent single-GPU AWQ code-pair & lifecycle break-even table
    cp = receipts["awq-codepair-independent-gpu.json"]
    _require(
        cp["fixture"]["K"] == 8704
        and cp["fixture"]["N"] == 5120
        and cp["fixture"]["weights_words"] == 8704 * 5120 // 8
        and cp["initial_failure"]["diagnostic"]["bitdiff_count"] == 960
        and cp["initial_failure"]["diagnostic"]["zero_sign_only_count"] == 960
        and cp["initial_failure"]["diagnostic"]["numerdiff_count"] == 0,
        "awq-codepair-independent-gpu.json fixture/failure mismatch",
    )
    run_summaries = []
    for idx, run in enumerate(cp["runs"], 1):
        c_med_ms = median(run["projection_samples_ms"]["control"])
        p_med_ms = median(run["projection_samples_ms"]["candidate"])
        _require(
            math.isclose(c_med_ms, run["projection_median_ms"]["control"], rel_tol=1e-7)
            and math.isclose(p_med_ms, run["projection_median_ms"]["candidate"], rel_tol=1e-7),
            f"Codepair run {idx} median does not match raw samples",
        )
        c_us = c_med_ms * 1000.0
        p_us = p_med_ms * 1000.0
        pack_us = median(run["packing_samples_ms"]) * 1000.0
        gain_pct = (c_us - p_us) / c_us * 100.0
        breakeven = math.ceil(pack_us / (c_us - p_us))
        run_summaries.append((c_us, p_us, pack_us, gain_pct, breakeven))
        expect_text("docs/AWQ_CODEPAIR_LIFECYCLE.md", lifecycle_doc,
                    f"| {idx} | {c_us:.2f} µs | {p_us:.2f} µs | {pack_us:.2f} µs | {breakeven} projections |")

    (c1, p1, _, g1, _), (c2, p2, _, g2, _) = run_summaries
    expect_text("README.md", readme_en, f"{c1:.2f}→{p1:.2f} µs and {c2:.2f}→{p2:.2f} µs ({g1:.1f}% and {g2:.1f}% lower latency)")
    expect_text("README.zh-CN.md", readme_zh, f"{c1:.2f}→{p1:.2f} µs 和 {c2:.2f}→{p2:.2f} µs（降低 {g1:.1f}% 和 {g2:.1f}%）")
    expect_text("README.md", readme_en, "960 signed-zero bits")
    expect_text("README.zh-CN.md", readme_zh, "960 个带符号零")
    mib_words = (cp["fixture"]["weights_words"] * 4) / (1024 * 1024)
    expect_text("docs/AWQ_CODEPAIR_LIFECYCLE.md", lifecycle_doc, f"{cp['fixture']['weights_words']:,} words = {mib_words:.2f} MiB")

    # 7. Standalone dispatch trace (results/awq-codepair-standalone-dispatch.json)
    disp = receipts["awq-codepair-standalone-dispatch.json"]["profiled_run"]
    counts = {op["route"]: op["count"] for op in disp["operations"]}
    _require(
        counts == {"control method 6 standalone": 8, "candidate paired standalone": 8, "pack layout": 7}
        and sum(counts.values()) == 23 == disp["target_dispatches"] == disp["target_distinct_dispatches"] == disp["target_hip_launch_correlations"]
        and disp["single_process"] is True,
        "awq-codepair-standalone-dispatch.json dispatch count mismatch",
    )
    expect_text("README.md", readme_en, "eight times each and the packing symbol seven times. All 23 target dispatches")
    expect_text("README.zh-CN.md", readme_zh, "各 8 次、转码核 7 次，23 次目标调度")

    # 8. Near-window verify budget & production wide AWQ stream weighted arithmetic
    budget = receipts["near-window-verify-budget.json"]["captures"]
    g_spans = [r["median_ms"]["graph_span"] for r in budget["awq-gate-tile-meta-v2"]]
    d_spans = [r["median_ms"]["graph_span"] for r in budget["draft-deep-window-v1"]]
    expect_text("docs/NEAR_WINDOW_BUDGET.md", budget_doc, f"{min(g_spans):.2f}-{max(g_spans):.2f} ms")
    expect_text("docs/NEAR_WINDOW_BUDGET.md", budget_doc, f"{min(d_spans):.2f}-{max(d_spans):.2f} ms")
    slower = budget["awq-gate-tile-meta-v2"][0]["median_ms"]
    pv_share = round(slower["attention_pv"] / slower["graph_span"] * 100)
    qk_share = round(slower["attention_qk"] / slower["graph_span"] * 100)
    _require(pv_share == 33 and qk_share == 14, "Near-window PV/QK share mismatch")
    halved_awq = slower["graph_span"] - slower["awq_projections"] / 2.0
    expect_text("docs/NEAR_WINDOW_BUDGET.md", budget_doc, f"{slower['awq_projections']:.2f} ms")
    expect_text("docs/NEAR_WINDOW_BUDGET.md", budget_doc, f"{halved_awq:.2f} ms")

    stream_rcpt = receipts["production-wide-awq-stream.json"]
    _require(stream_rcpt["weighted_ms_is_full_model_latency"] is False and stream_rcpt["whole_model_replayed"] is False,
             "production-wide-awq-stream.json scope flags invalid")
    inv = stream_rcpt["invocation_counts"]
    for wrow in stream_rcpt["weighted_projection_ms"]:
        matching = [
            c for c in stream_rcpt["comparisons"]
            if c["rank"] == wrow["rank"] and c["rows"] == wrow["rows"] and c["projection"] in inv
        ]
        _require(len(matching) == len(inv), "Missing comparison rows for weighted projection sum")
        orig_sum = sum(inv[c["projection"]] / 3.0 * c["graph_ms"][0] for c in matching)
        cand_sum = sum(inv[c["projection"]] / 3.0 * c["graph_ms"][1] for c in matching)
        _require(
            math.isclose(orig_sum, wrow["original_ms"], abs_tol=1e-5)
            and math.isclose(cand_sum, wrow["candidate_ms"], abs_tol=1e-5),
            "production-wide-awq-stream.json weighted_projection_ms arithmetic mismatch",
        )

    # 9. Honest open 255K end-to-end target & 8f95cdb documentation statement
    _require(
        receipts["production-integrated-capture.json"]["end_to_end_100_single_and_40_per_stream_b8_verified"] is False,
        "255K end-to-end receipt flag cannot be True without replay evidence",
    )
    expect_text("README.md", readme_en, "100 tokens/s for one stream and 40 tokens/s per stream for eight concurrent requests remain open")
    expect_text("README.zh-CN.md", readme_zh, "单路 100 token/s 和八路每路 40 token/s 仍待真实请求端到端验证")
    expect_text("README.md", readme_en, "its decode rate is null, not zero")
    expect_text("README.zh-CN.md", readme_zh, "解码速率为空而非零")
    return claims_checked


def verify_awq_cpu_self_check() -> int:
    """Fast deterministic CPU verification of AWQ wide packing, gate layouts, and bit-exact FP16 dequantization."""
    checks = 0

    # 1. Wide activation pack/unpack bijection across SOURCE in (0, 16, 32) & GateOut PackedOut inverse
    for source in (0, 16, 32):
        sample = [[((r * 131 + c * 17) ^ 0x8000 if (r + c) % 19 == 0 else (r * 257 + c)) & 0xFFFF for c in range(128)] for r in range(7)]
        packed = pack_wide_rows_bits(sample, source=source, width=8)
        recovered = unpack_wide_rows_bits(packed, 7, 128, source=source, width=8, verify_zero_padding=True)
        _require(recovered == sample, f"Wide activation round-trip failed for SOURCE={source}")
        checks += 1

    # Gate PackedOut address is exact inverse of pack_wide_rows(..., SOURCE=32, WIDTH=8)
    gate_rows = [[(0x3C00 + ((r * 97 + c) % 512)) & 0xFFFF for c in range(256)] for r in range(6)]
    expected_packed = pack_wide_rows_bits(gate_rows, source=32, width=8)
    actual_packed = [0] * (8 * 256)
    for r in range(8):
        for c in range(256):
            actual_packed[gate_stream_packed_out_address(r, c)] = gate_rows[r][c] if r < 6 else 0
    _require(actual_packed == expected_packed, "gate8_stream PackedOut address disagrees with layout.py SOURCE=32")
    checks += 1

    # 2. GCN ds_bpermute vs ds_swizzle equivalence across all 64 lanes and 8 quartets
    for lane in range(64):
        for quartet in range(8):
            _require(
                gcn_ds_bpermute_source_lane(lane, quartet) == gcn_ds_swizzle_source_lane(lane, quartet),
                f"ds_bpermute vs ds_swizzle mismatch at lane={lane}, quartet={quartet}",
            )
    checks += 1

    # 3. Exhaustive 0x6400 FP16 bias-trick dequantization across all 16x16 (code, zero) pairs & scales
    for scale_val in (0.03125, 0.0625, 0.125, 0.25, 0.037109375, -0.193359375):
        s_bits = float_to_fp16_bits(scale_val)
        s_f16 = fp16_bits_to_float(s_bits)
        for zero in range(16):
            meta = encode_awq_metadata(s_bits, zero)
            for code in range(16):
                got_bits = dequant_awq_nibble_fp16_bits(code, meta)
                ref_bits = 0x0000 if code == zero else float_to_fp16_bits((code - zero) * s_f16)
                # Note (-0.0) when code == zero with negative scale: (0.0) * (-s) is -0.0 in IEEE-754!
                if code == zero and scale_val < 0:
                    ref_bits = 0x8000
                _require(
                    got_bits == ref_bits and (AWQ_FP16_BIAS_HALF | code) == float_to_fp16_bits(1024.0 + code),
                    f"0x6400 dequant mismatch for code={code}, zero={zero}, scale={scale_val}",
                )
    checks += 1

    # 4. Code-pair permutation & Triton PAIRED_CODES dequantization parity + non-idempotence
    for word in (0x76543210, 0xFEDCBA98, 0x01234567, 0xCAFEBABE):
        paired = pair_word_codes(word)
        unpaired_codes = unpack_unpaired_word_codes(word)
        _require(unpack_halfpair_word_codes(paired) == unpaired_codes, "HIP paired vs unpaired nibble order mismatch")
        _require(triton_dequant_paired_word_codes(paired) == unpaired_codes, "Triton PAIRED_CODES shift order mismatch")
    _require(pair_word_codes(pair_word_codes(0x76543210)) != pair_word_codes(0x76543210), "pair_codes must be non-idempotent")
    _require(pair_word_codes(pair_word_codes(pair_word_codes(0x76543210))) == 0x76543210, "pair_codes must have order 3")
    checks += 1

    # 5. Fused AWQ gate heterogeneous within-group layout pack/unpack & 3-variant bit-exact kernel parity
    k, n, rows = 128, 32, 7
    x_bits = [
        [float_to_fp16_bits(((r * k + c) % 11 - 5) / 16.0) for c in range(k)]
        for r in range(rows)
    ]
    codes = [
        [[(kc * 7 + 3 * side + 5 * col) % 16 for col in range(n)] for side in range(2)]
        for kc in range(k)
    ]
    meta = [
        [
            [
                encode_awq_metadata(0x2800 + ((g + side + col) % 3) * 0x0400, (3 * g + side + 5 * col) % 16)
                for col in range(n)
            ]
            for side in range(2)
        ]
        for g in range(k // 128)
    ]
    packed_x = pack_wide_rows_bits(x_bits, source=0, width=8)
    dense_ref = reference_gate_dense_bits(x_bits, codes, meta, fp64_silu=False)

    for variant, layout in ((0, "tile_major"), (1, "group_major"), (2, "tile_major"), (0, "embedded_272")):
        w_words, m_words = pack_gate_layout(codes, meta, layout=layout)
        u_codes, u_meta = unpack_gate_layout(w_words, m_words, k=k, n=n, layout=layout)
        _require(u_codes == codes and u_meta == meta, f"Gate unpack mismatch for layout={layout}")
        sim_out = simulate_gate_kernel_bits(
            packed_x, w_words, m_words, k=k, n=n, rows=rows, variant=variant, layout=layout, packed_out=False
        )
        _require(sim_out == dense_ref, f"Fused gate bit-exact mismatch for variant={variant}, layout={layout}")
        checks += 1

    n_wide = 128
    codes_wide = [
        [[(kc * 7 + 3 * side + 5 * col) % 16 for col in range(n_wide)] for side in range(2)]
        for kc in range(k)
    ]
    meta_wide = [
        [
            [
                encode_awq_metadata(0x2800 + ((g + side + col) % 3) * 0x0400, (3 * g + side + 5 * col) % 16)
                for col in range(n_wide)
            ]
            for side in range(2)
        ]
        for g in range(k // 128)
    ]
    dense_wide = reference_gate_dense_bits(x_bits, codes_wide, meta_wide, fp64_silu=False)
    w0, m0 = pack_gate_layout(codes_wide, meta_wide, layout="tile_major")
    sim_packed_out = simulate_gate_kernel_bits(
        packed_x, w0, m0, k=k, n=n_wide, rows=rows, variant=0, layout="tile_major", packed_out=True
    )
    assert isinstance(sim_packed_out, list) and isinstance(sim_packed_out[0], int)
    _require(
        sim_packed_out == pack_wide_rows_bits(dense_wide[:rows], source=32, width=8),
        "Fused gate PackedOut buffer does not match pack_wide_rows(dense_wide[:rows], SOURCE=32)",
    )
    checks += 1
    return checks


def validate_portfolio(root: Path, extra_receipts: Sequence[Path] = ()) -> dict[str, Any]:
    """Run all portfolio integrity checks and return a structured JSON-serializable summary."""
    start = perf_counter()
    results_dir = root / "results"
    _require(results_dir.is_dir(), f"Missing results directory under {root}")
    receipt_paths = sorted(results_dir.glob("*.json"))
    _require(len(receipt_paths) >= 31, f"Expected at least 31 committed JSON receipts, found {len(receipt_paths)}")

    receipts = {p.name: _load_json_strict(p) for p in receipt_paths}
    links_checked = verify_markdown_links(root)
    hashes_checked = verify_source_and_binary_hashes(root, receipts)
    claims_checked = verify_readme_and_doc_claims(root, receipts)

    streaming_nodes = 0
    for name, payload in receipts.items():
        streaming_nodes += audit_streaming_receipt_invariants(payload, name)
    for extra in extra_receipts:
        payload = _load_json_strict(extra)
        streaming_nodes += audit_streaming_receipt_invariants(payload, str(extra))

    awq_checks = verify_awq_cpu_self_check()
    elapsed_ms = (perf_counter() - start) * 1000.0
    return {
        "ok": True,
        "receipts_verified": len(receipts),
        "extra_receipts_verified": len(extra_receipts),
        "markdown_links_verified": links_checked,
        "sha256_pins_verified": hashes_checked,
        "readme_and_doc_claims_verified": claims_checked,
        "streaming_invariant_nodes_audited": streaming_nodes,
        "awq_cpu_reference_checks": awq_checks,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Portfolio repository root (defaults to parent of mi210_longctx)",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        action="append",
        default=[],
        help="Additional streaming replay receipt JSON file(s) to audit against the 8f95cdb invariant",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON only")
    args = parser.parse_args(argv)

    try:
        summary = validate_portfolio(args.root.resolve(), extra_receipts=args.receipt)
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"PASS: verified {summary['receipts_verified']} receipts, "
            f"{summary['readme_and_doc_claims_verified']} README/doc numeric claims, "
            f"{summary['sha256_pins_verified']} SHA-256 provenance pins, "
            f"{summary['markdown_links_verified']} links, "
            f"and {summary['awq_cpu_reference_checks']} AWQ CPU layout/dequant checks "
            f"in {summary['elapsed_ms']:.2f} ms."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
