"""Gate paired one-pass, KV-empty A/A, B/B and A/B receipts."""

import argparse
from datetime import datetime
import json
from pathlib import Path

from .replay_compare import compare, validate_manifest


def first_pass_identity(receipt):
    if receipt.get("replays") != []:
        raise ValueError("The matrix requires one-pass receipts (--repeats 0)")
    phase = receipt["cold"]
    requests = phase.get("requests", [phase])
    if not requests:
        raise ValueError("Empty request phase")
    if any(type(r.get("cached_tokens")) is not int or r["cached_tokens"] != 0 for r in requests):
        raise ValueError("The matrix requires observed zero cached inputs per request")
    timestamps = [datetime.fromisoformat(r["request_started_at_utc"]) for r in requests]
    if any(t.utcoffset() is None for t in timestamps):
        raise ValueError("Request-start timestamps must include a timezone")
    return min(timestamps)


def replay_matrix(a1, a2, b1, b2):
    receipts = (a1, a2, b1, b2)
    if len({first_pass_identity(r) for r in receipts}) != 4:
        raise ValueError("Repeated request-start timestamp; use four independent receipts")
    manifests = [validate_manifest(r["manifest"]) for r in receipts]
    if manifests[0] != manifests[1] or manifests[2] != manifests[3]:
        raise ValueError("Self-repeat manifests differ")
    if manifests[0]["variant"] == manifests[2]["variant"]:
        raise ValueError("A/B must declare distinct variants")
    pairs = {
        name: compare(x, y, require_known_process_state=True)
        for name, x, y in (("a_a", a1, a2), ("b_b", b1, b2),
                           ("a_b_first", a1, b1), ("a_b_repeat", a2, b2))
    }
    exact = {name: report["all_exact"] for name, report in pairs.items()}
    if not exact["a_a"] or not exact["b_b"]:
        decision = "self_repeat_failure"
    elif not exact["a_b_first"] or not exact["a_b_repeat"]:
        decision = "cross_variant_failure"
    else:
        decision = "exact_serialized_outputs"
    return {
        "acceptance": decision,
        "all_exact": all(exact.values()),
        "pair_exact": exact,
        "operator_declared_process_state": a1["process_state_at_first_request"],
        "scope": "One-pass KV-empty serialized-output comparison; no server or hardware attestation",
        "comparisons": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("a1", "a2", "b1", "b2"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    receipts = [json.loads(p.read_text(encoding="utf-8-sig"))
                for p in (args.a1, args.a2, args.b1, args.b2)]
    result = replay_matrix(*receipts)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
