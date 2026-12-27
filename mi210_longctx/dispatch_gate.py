"""Check normalized, untimed TP2 dispatch evidence, not output parity.

Raw profiler and identity logs must be retained and reviewed separately.
This checks recorded observations; it cannot attest their provenance.
"""
import argparse
import json
from pathlib import Path

from .replay_compare import valid_digest

BATCH_ROWS = {14, 28, 42, 56}
FACTORS = {
    "batch-verify": ("SGLANG_GFX90A_BATCH_VERIFY_TP2_AR", "rccl", "native-tp2"),
    "awq-codepair": ("SGLANG_GFX90A_AWQ_INPLACE_CODES_LIB", "unpaired", "paired"),
}


def rank_records(receipt):
    ranks = receipt["ranks"]
    if len(ranks) != 2 or {r["rank"] for r in ranks} != {0, 1}:
        raise ValueError("Require both TP ranks")
    if len({r["uuid"] for r in ranks}) != 2 or len({r["pid"] for r in ranks}) != 2:
        raise ValueError("Require distinct physical devices and processes")
    for r in ranks:
        if (not r["uuid"] or type(r["pid"]) is not int or r["pid"] <= 0
                or type(r["process_start_ticks"]) is not int or r["process_start_ticks"] <= 0):
            raise ValueError("Missing process/device identity")
        if not all(valid_digest(r[k]) for k in ("trace_sha256", "loaded_build_sha256")):
            raise ValueError("Missing raw trace or loaded build digest")
    return {r["rank"]: r for r in ranks}


def check_dispatch(control, candidate):
    experiment = control["experiment"]
    if candidate["experiment"] != experiment or experiment not in FACTORS:
        raise ValueError("Unpaired or unknown experiment")
    flag, a_route, b_route = FACTORS[experiment]
    if control["variant"] != "control" or candidate["variant"] != "candidate":
        raise ValueError("Require control then candidate")
    for receipt in (control, candidate):
        if receipt["timed"] is not False:
            raise ValueError("Profile diagnostics must be separate from timing")
        if not valid_digest(receipt["workload_sha256"]):
            raise ValueError("Missing workload digest")
    if control["workload_sha256"] != candidate["workload_sha256"]:
        raise ValueError("Unpaired diagnostic workload")
    a_flags, b_flags = control["effective_flags"], candidate["effective_flags"]
    if set(a_flags) != set(b_flags) or {k for k in a_flags if a_flags[k] != b_flags[k]} != {flag}:
        raise ValueError("Change exactly the declared effective flag")
    if experiment == "batch-verify" and (a_flags[flag], b_flags[flag]) != ("0", "1"):
        raise ValueError("Wrong batch-verify flag values")
    if experiment == "awq-codepair" and (a_flags[flag] != "" or not b_flags[flag]):
        raise ValueError("Wrong code-pair enablement")
    a_ranks, b_ranks = rank_records(control), rank_records(candidate)
    for rank, a in a_ranks.items():
        b = b_ranks[rank]
        if a["uuid"] != b["uuid"] or a["loaded_build_sha256"] != b["loaded_build_sha256"]:
            raise ValueError("Unpaired rank hardware or loaded build")
        if (a["pid"], a["process_start_ticks"]) == (b["pid"], b["process_start_ticks"]):
            raise ValueError("Require independently created processes")
        if a["trace_sha256"] == b["trace_sha256"]:
            raise ValueError("Reused raw trace")
        a_rows, b_rows = a["observations"], b["observations"]
        if not a_rows or [r["rows"] for r in a_rows] != [r["rows"] for r in b_rows]:
            raise ValueError("Require matched executed diagnostic shapes")
        allowed = BATCH_ROWS if experiment == "batch-verify" else set(range(1, 9))
        if any(type(r["rows"]) is not int or r["rows"] not in allowed for r in a_rows + b_rows):
            raise ValueError("Diagnostic shape outside claimed route")
        if any(r["route"] != a_route for r in a_rows) or any(r["route"] != b_route for r in b_rows):
            raise ValueError(f"Wrong observed dispatch on rank {rank}")
        if experiment == "awq-codepair":
            eligible = a["eligible_layers"]
            if not eligible or len(set(eligible)) != len(eligible) or sorted(eligible) != sorted(b["eligible_layers"]):
                raise ValueError("Mismatched eligible layer inventory")
            if a["paired_layers"] or sorted(b["paired_layers"]) != sorted(eligible):
                raise ValueError("Pair each freshly loaded eligible layer exactly once in B only")
    return {"experiment": experiment, "dispatch_evidence_consistent": True,
            "scope": "Normalized trace/identity observations only; no provenance or output attestation"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        result = check_dispatch(*(json.loads(p.read_text(encoding="utf-8-sig"))
                                  for p in (args.control, args.candidate)))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"Dispatch evidence rejected: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()