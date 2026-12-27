"""Audit direct HIP launches in a per-process rocprofv3 CSV trace.

This does not infer graph replay, scheduler rows, physical device UUID, or
request boundaries. Those require separate execution and identity evidence.
"""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path


def audit_direct_launches(kernel_path, hip_path, *, pid, agent, symbols):
    if pid <= 0 or not agent or not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("Require one expected PID, agent and distinct exact symbols")
    hip_bytes = hip_path.read_bytes()
    kernel_bytes = kernel_path.read_bytes()
    with io.StringIO(hip_bytes.decode("utf-8-sig"), newline="") as f:
        launches = defaultdict(list)
        for row in csv.DictReader(f):
            if row["Function"] == "hipLaunchKernel":
                launches[row["Correlation_Id"]].append(row)
    counts = Counter()
    dispatch_ids = set()
    correlations = set()
    with io.StringIO(kernel_bytes.decode("utf-8-sig"), newline="") as f:
        for row in csv.DictReader(f):
            symbol = row["Kernel_Name"]
            if symbol not in symbols:
                continue
            if row["Kind"] != "KERNEL_DISPATCH" or row["Agent_Id"] != agent:
                raise ValueError("Target dispatch has wrong kind or agent")
            dispatch, correlation = row["Dispatch_Id"], row["Correlation_Id"]
            if dispatch in dispatch_ids or correlation in correlations:
                raise ValueError("Duplicate target dispatch or correlation")
            if not dispatch or not correlation or correlation == "0":
                raise ValueError("Missing target dispatch or correlation")
            matched = launches[correlation]
            if len(matched) != 1 or int(matched[0]["Process_Id"]) != pid:
                raise ValueError("Target requires exactly one direct HIP launch from expected PID")
            dispatch_ids.add(dispatch)
            correlations.add(correlation)
            counts[symbol] += 1
    if set(counts) != set(symbols):
        raise ValueError("One or more exact target symbols were not dispatched")
    return {
        "scope": "Direct per-process HIP launch correlations only; not graph replay or request attestation",
        "kernel_trace_sha256": hashlib.sha256(kernel_bytes).hexdigest(),
        "hip_trace_sha256": hashlib.sha256(hip_bytes).hexdigest(),
        "agent": agent,
        "target_dispatches": len(dispatch_ids),
        "target_hip_launch_correlations": len(correlations),
        "symbol_counts": dict(counts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel_trace", type=Path)
    parser.add_argument("hip_trace", type=Path)
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--symbol", action="append", required=True)
    args = parser.parse_args()
    try:
        result = audit_direct_launches(args.kernel_trace, args.hip_trace,
                                       pid=args.pid, agent=args.agent, symbols=args.symbol)
    except (ValueError, KeyError, TypeError, OSError, csv.Error) as exc:
        parser.exit(1, f"Direct launch evidence rejected: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
