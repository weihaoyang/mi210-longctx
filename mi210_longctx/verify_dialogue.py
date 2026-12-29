"""Check single and eight-stream archive replay receipts without sending requests."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
import re

from .dialogue_speed import completed_normally

MIN_PROMPT = 250_000
MAX_PROMPT = 260_000
OUTPUT_FIELDS = {"token_ids", "logprobs", "top5"}
SHA256 = re.compile(r"[0-9a-f]{64}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def number(value):
    return type(value) in (int, float) and isfinite(value)


def check_request(row, limit, cold):
    prompt = row["prompt_tokens"]
    cached = row["cached_tokens"]
    completion = row["completion_tokens"]
    first = row["first_frame_tokens"]
    frames = row["token_frames"]
    seconds = row["decode_seconds"]
    rate = row["decode_tokens_per_second"]
    reason = row["finish_reason"]
    hashes = row["output_sha256"]
    require(type(prompt) is int and MIN_PROMPT <= prompt <= MAX_PROMPT, "Input outside the near-full window")
    require(type(cached) is int and 0 <= cached <= prompt
            and (cached == 0 if cold else cached > 0), "Cache metadata does not match the phase")
    require(completed_normally(reason), "A request did not complete normally")
    require(type(first) is int and type(completion) is int and 0 < first <= completion <= limit,
            "Invalid first-frame or completion token count")
    require(type(frames) is int and 1 <= frames <= 1 + completion - first
            and (frames == 1) == (first == completion), "Invalid token-frame count")
    require(number(seconds) and seconds >= 0
            and ((seconds == 0 and rate is None) or
                 (seconds > 0 and frames > 1 and number(rate)
                  and isclose(rate, (completion - first) / seconds))), "Inconsistent request rate")
    require(isinstance(hashes, dict) and hashes.keys() == OUTPUT_FIELDS
            and all(map(digest, hashes.values())), "Missing output fingerprints")
    return prompt, completion, reason, hashes


def batch_rates(phase, requests):
    seconds = phase["overlap_seconds"]
    rates = phase["overlap_decode_tokens_per_second"]
    counts = phase.get("overlap_tokens")
    require(number(seconds) and seconds >= 0 and isinstance(rates, list), "Invalid shared decode window")
    if seconds == 0:
        require(not rates and counts in (None, []), "No shared interval for the reported overlap")
        return []
    require(seconds <= min(row["decode_seconds"] for row in requests) + 1e-9,
            "Shared interval exceeds a request's decode span")
    require(len(rates) == len(requests) and all(number(rate) and rate >= 0 for rate in rates),
            "Need one overlap rate per request")
    if counts is None:
        counts = [round(rate * seconds) for rate in rates]
    require(isinstance(counts, list) and len(counts) == len(requests), "Need one overlap count per request")
    for rate, count, row in zip(rates, counts, requests, strict=True):
        require(type(count) is int and 0 <= count <= row["completion_tokens"] - row["first_frame_tokens"]
                and isclose(rate, count / seconds), "Inconsistent overlap rate or token count")
    return rates


def read_scope(receipt, parallel, minimum_replays):
    inputs = receipt["input_sha256"]
    if parallel == 1:
        inputs = [inputs]
    else:
        require(receipt["parallel"] == parallel, "Wrong number of concurrent requests")
        require(receipt["admission"] in ("one_batch", "independent_http_requests"), "Missing admission method")
    require(isinstance(inputs, list) and len(inputs) == parallel
            and all(map(digest, inputs)) and len(set(inputs)) == parallel, "Missing or duplicate input hashes")
    limit = receipt["max_new_tokens"]
    replays = receipt["replays"]
    require(type(limit) is int and limit >= 2, "Invalid generation limit")
    require(isinstance(replays, list) and len(replays) >= minimum_replays, "Insufficient warm replays")

    fingerprints = None
    phase_rates = []
    for index, phase in enumerate([receipt["cold"], *replays]):
        require(type(phase["repetition"]) is int and phase["repetition"] == index, "Incorrect phase order")
        requests = [phase] if parallel == 1 else phase["requests"]
        require(isinstance(requests, list) and len(requests) == parallel, "Wrong number of finished requests")
        actual = [check_request(row, limit, cold=index == 0) for row in requests]
        if fingerprints is None:
            fingerprints = actual
        require(fingerprints == actual, "Output tokens, logprobs, top-5 or finish metadata changed between phases")
        if parallel == 1:
            rate = phase["decode_tokens_per_second"]
            rates = [] if rate is None else [rate]
        else:
            rates = batch_rates(phase, requests)
        phase_rates.append(rates)
    return (inputs, limit, receipt.get("admission"), fingerprints), phase_rates


def check(candidate_single, candidate_batch, reference_single, reference_batch, *, minimum_replays=1):
    require(type(minimum_replays) is int and minimum_replays >= 1, "Need at least one warm replay")
    report = {}
    for label, parallel, threshold, candidate, reference in (
        ("single", 1, 100, candidate_single, reference_single),
        ("eight", 8, 40, candidate_batch, reference_batch),
    ):
        current, rates = read_scope(candidate, parallel, minimum_replays)
        control, _ = read_scope(reference, parallel, minimum_replays)
        require(current == control, f"{label}: inputs, admission, limits or fingerprints differ from the reference")
        report[label] = {
            "parity": True,
            "threshold_tokens_per_second": threshold,
            "cold": rates[0],
            "warm": rates[1:],
            "throughput_pass": all(len(values) == parallel and min(values) > threshold for values in rates),
        }
    report["pass"] = all(x["throughput_pass"] for x in report.values())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("candidate-single", "candidate-batch", "reference-single", "reference-batch"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--minimum-replays", type=int, default=1)
    args = parser.parse_args()
    try:
        paths = (args.candidate_single, args.candidate_batch, args.reference_single, args.reference_batch)
        receipts = [json.loads(path.read_text(encoding="utf-8-sig")) for path in paths]
        result = check(*receipts, minimum_replays=args.minimum_replays)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
