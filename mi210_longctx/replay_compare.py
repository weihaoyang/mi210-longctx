"""Compare paired SGLang replay receipts; no GPU, model weights, or prompts needed."""

import argparse
import json
from pathlib import Path
from statistics import median
from math import isfinite
import re

from .dialogue_speed import finish_type

FIELDS = ("token_ids", "logprobs", "top5")
REQUIRED_BASE = ("engine_revision", "model_revision", "tokenizer_revision",
                 "hardware", "rocm", "tp", "kv_dtype", "context_capacity")


def validate_manifest(manifest):
    """Operator-declared identities, not verified by the remote client."""
    if not isinstance(manifest, dict) or set(manifest) != {"base", "variant"}:
        raise ValueError("Manifest requires base and variant")
    base, variant = manifest["base"], manifest["variant"]
    if not isinstance(base, dict) or not isinstance(variant, dict) or not variant:
        raise ValueError("Manifest base and variant must be objects; variant cannot be empty")
    missing = [key for key in REQUIRED_BASE if not base.get(key)]
    if missing:
        raise ValueError(f"Missing manifest identities: {', '.join(missing)}")
    return manifest


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def first_divergence(left, right):
    """Return 1-based first differing prefix, including end-of-stream mismatch."""
    for i, (a, b) in enumerate(zip(left, right), 1):
        if a != b:
            return i
    return min(len(left), len(right)) + 1 if len(left) != len(right) else None


def checked_trace(row):
    trace = row.get("output_trace_sha256")
    if trace is None:
        return None
    if not isinstance(trace, dict) or set(trace) != set(FIELDS):
        raise ValueError("Invalid prefix digest fields")
    for series in trace.values():
        if not isinstance(series, list) or len(series) != row["completion_tokens"]:
            raise ValueError("Incomplete prefix digest trace")
        if not all(map(valid_digest, series)):
            raise ValueError("Invalid prefix digests")
    return trace


def phases(receipt):
    rows = [receipt["cold"], *receipt["replays"]]
    for phase in rows:
        yield phase.get("requests", [phase])


def checked_rate(row, name):
    value = row[name]
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError(f"Missing or invalid {name}")
    return value


def decode_rate(row):
    if row["decode_tokens_per_second"] is None:
        span = row.get("decode_seconds")
        if type(span) not in (int, float) or span != 0:
            raise ValueError("Undefined decode rate requires a zero observed decode span")
        return None
    return checked_rate(row, "decode_tokens_per_second")


def compare(left, right, *, require_known_process_state=False):
    """Match requests by ordered input identity, phase and slot; refuse confounds."""
    a, b = validate_manifest(left["manifest"]), validate_manifest(right["manifest"])
    if a["base"] != b["base"]:
        raise ValueError("Base manifests differ; change exactly the declared variant")
    for key in ("input_sha256", "max_new_tokens", "parallel", "admission"):
        if left.get(key) != right.get(key):
            raise ValueError(f"Unpaired workload: {key}")
    process_states = [r.get("process_state_at_first_request", "unknown") for r in (left, right)]
    if any(state not in ("process-first", "warmed-process", "unknown") for state in process_states):
        raise ValueError("Invalid process-state declaration")
    if process_states[0] != process_states[1]:
        raise ValueError("Unpaired process-state declarations")
    if require_known_process_state and process_states[0] == "unknown":
        raise ValueError("Process state must be explicitly declared for this comparison")
    expected = left.get("parallel", 1)
    if type(expected) is not int or expected <= 0:
        raise ValueError("Invalid concurrency")
    digests = left["input_sha256"]
    digests = [digests] if isinstance(digests, str) else digests
    if not isinstance(digests, list) or len(digests) != expected or not all(map(valid_digest, digests)) or len(set(digests)) != expected:
        raise ValueError("Input identity count does not match concurrency")
    pairs = []
    for phase, (aa, bb) in enumerate(zip(phases(left), phases(right), strict=True)):
        if len(aa) != expected or len(bb) != expected:
            raise ValueError("Incomplete phase")
        for slot, (x, y) in enumerate(zip(aa, bb, strict=True)):
            for key in ("prompt_tokens", "cached_tokens"):
                if type(x.get(key)) is not int or type(y.get(key)) is not int or x[key] != y[key] or x[key] < 0:
                    raise ValueError(f"Unpaired {key} at phase {phase}, slot {slot}")
            if any(finish_type(row.get("finish_reason")) not in ("stop", "length") for row in (x, y)):
                raise ValueError("Unfinished or aborted stream")
            if any(type(row.get("completion_tokens")) is not int or not 0 < row["completion_tokens"] <= left["max_new_tokens"] for row in (x, y)):
                raise ValueError("Invalid output length")
            hashes = x["output_sha256"], y["output_sha256"]
            if not all(valid_digest(h.get(k)) for h in hashes for k in FIELDS):
                raise ValueError("Invalid output digests")
            matches = {k: hashes[0][k] == hashes[1][k] for k in FIELDS}
            xt, yt = checked_trace(x), checked_trace(y)
            paired_trace = xt is not None and yt is not None
            mismatches = {}
            for k in FIELDS:
                diverged = first_divergence(xt[k], yt[k]) if paired_trace else None
                if paired_trace and matches[k] != (diverged is None):
                    raise ValueError("Output hash contradicts prefix trace")
                if not matches[k]:
                    mismatches[k] = diverged
            same_completion = (x["completion_tokens"] == y["completion_tokens"]
                               and x["finish_reason"] == y["finish_reason"])
            x_rate, y_rate = decode_rate(x), decode_rate(y)
            pairs.append({
                "phase": phase, "slot": slot, "cached_tokens": x["cached_tokens"],
                "input_sha256": digests[slot],
                "output_tokens": [x["completion_tokens"], y["completion_tokens"]],
                "first_frame_tokens": [x.get("first_frame_tokens"), y.get("first_frame_tokens")],
                "request_started_at_utc": [x.get("request_started_at_utc"), y.get("request_started_at_utc")],
                "same_completion": same_completion,
                "matched_fields": matches, "first_divergence_1_based": mismatches,
                "decode_speedup": y_rate / x_rate if x_rate is not None and y_rate is not None else None,
                "request_speedup": checked_rate(y, "request_tokens_per_second") / checked_rate(x, "request_tokens_per_second"),
                "ttft_ratio": checked_rate(y, "ttft_seconds") / checked_rate(x, "ttft_seconds"),
                "time_to_last_token_ratio": (y["completion_tokens"] / checked_rate(y, "request_tokens_per_second")) /
                                            (x["completion_tokens"] / checked_rate(x, "request_tokens_per_second")),
            })
    if not pairs:
        raise ValueError("No paired requests")
    exact = [p for p in pairs if p["same_completion"] and all(p["matched_fields"].values())]

    def summarize(rows):
        comparable = [p for p in rows if p["same_completion"]]
        decode = [p["decode_speedup"] for p in comparable if p["decode_speedup"] is not None]
        return {"pairs": len(rows), "comparable_length_pairs": len(comparable),
                "comparable_decode_pairs": len(decode),
                "median_decode_speedup": median(decode) if decode else None,
                "median_request_speedup": median(p["request_speedup"] for p in comparable) if comparable else None,
                "median_ttft_ratio": median(p["ttft_ratio"] for p in rows),
                "median_time_to_last_token_ratio": median(p["time_to_last_token_ratio"] for p in comparable) if comparable else None}

    return {
        "control_variant": a["variant"], "candidate_variant": b["variant"],
        "operator_manifest": a["base"],
        "process_state_at_first_request": process_states[0],
        "process_state_is_operator_declared": True,
        "pairs": len(pairs), "exact_pairs": len(exact), "all_exact": len(exact) == len(pairs),
        "matched_pairs_by_field": {key: sum(p["matched_fields"][key] for p in pairs) for key in FIELDS},
        "performance_by_phase": {str(i): summarize([p for p in pairs if p["phase"] == i])
                                 for i in sorted({p["phase"] for p in pairs})},
        "performance_all_phases": summarize(pairs),
        "results": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--require-exact", action="store_true", help="Return nonzero if any output differs")
    parser.add_argument("--require-known-process-state", action="store_true", help="Reject unknown process-state declarations")
    args = parser.parse_args()
    a, b = (json.loads(path.read_text(encoding="utf-8-sig")) for path in (args.control, args.candidate))
    report = compare(a, b, require_known_process_state=args.require_known_process_state)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if args.require_exact and not report["all_exact"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
