"""Summarize target-verification kernels from SGLang ROCm profiler exports."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median


def family(name):
    if name == "pv_piecewise.kd":
        return "attention_pv"
    if name == "qk_fp8_decode_table.kd":
        return "attention_qk"
    if any(x in name for x in ("gate_paired_", "awq_local_split_", "awq_stream_")):
        return "awq_projections"
    if "cross_device_reduce" in name or name.startswith("ncclDevKernel"):
        return "tp_reduce"
    if name in {"branch_verify_kernel.kd", "_causal_conv1d_update_kernel.kd"}:
        return "gdn_recurrence_and_conv"
    if "project_fp16_head" in name:
        return "vocabulary_projection"
    return "other_kernels"


def timeline(kernels):
    boundaries = []
    for k in kernels:
        if k["dur"] <= 0:
            continue
        name = family(k["name"])
        boundaries.extend(((k["ts"], name, 1), (k["ts"] + k["dur"], name, -1)))
    active = defaultdict(int)
    elapsed = defaultdict(float)
    previous = min(x[0] for x in boundaries)
    for now, name, delta in sorted(boundaries):
        if now > previous:
            running = [key for key, count in active.items() if count]
            if not running:
                bucket = "gap"
            elif len(running) == 1:
                bucket = running[0]
            else:
                bucket = "overlap_between_families"
            elapsed[bucket] += (now - previous) / 1000
        active[name] += delta
        previous = now
    elapsed["graph_span"] = sum(elapsed.values())
    return elapsed


def summarize(path, layers):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as f:
        events = json.load(f)["traceEvents"]
    launches = {
        event["args"]["correlation"]
        for event in events
        if event.get("ph") == "X"
        and event.get("cat") == "cuda_runtime"
        and "GraphLaunch" in event["name"]
    }
    graphs = defaultdict(list)
    for event in events:
        if event.get("ph") == "X" and event.get("cat") == "kernel":
            correlation = event["args"].get("correlation")
            if correlation in launches:
                graphs[correlation].append(event)

    rounds = []
    for kernels in graphs.values():
        categories = [family(kernel["name"]) for kernel in kernels]
        if categories.count("attention_qk") == categories.count("attention_pv") == layers:
            devices = {kernel["args"]["device"] for kernel in kernels}
            if len(devices) != 1:
                raise ValueError("Expected a separate input trace for each TP rank")
            rounds.append(timeline(kernels))
    if not rounds:
        raise ValueError("No graph matched the target QK/PV signature")
    keys = sorted(set().union(*(row.keys() for row in rounds)))
    spans = [row["graph_span"] for row in rounds]
    return {
        "verify_graphs": len(rounds),
        "median_ms": {key: round(median(row.get(key, 0.) for row in rounds), 6) for key in keys},
        "max_captured_graph_ms": round(max(spans), 6),
        "min_captured_graph_ms": round(min(spans), 6),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="+", help="One GPU profiler trace per TP rank")
    parser.add_argument("--dense-layers", type=int, default=16)
    args = parser.parse_args()
    if args.dense_layers < 1:
        parser.error("--dense-layers must be positive")
    print(json.dumps([summarize(path, args.dense_layers) for path in args.trace], indent=2))


if __name__ == "__main__":
    main()
