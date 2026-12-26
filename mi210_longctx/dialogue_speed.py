"""Measure received tokens from SGLang's streaming /generate endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from threading import Barrier
from time import perf_counter
from urllib.request import Request, urlopen


def finish_type(reason):
    return reason.get("type") if isinstance(reason, dict) else reason


def stream_requests(base_url, inputs, limit, timeout, *, verify_output=False, trace_output=False):
    if trace_output and not verify_output:
        raise ValueError("Output tracing requires verification")
    atomic = len(inputs) > 1
    payload = {
        "input_ids": inputs if atomic else inputs[0],
        "sampling_params": {"temperature": 0, "max_new_tokens": limit},
        "stream": True,
    }
    if verify_output:
        payload.update(return_logprob=True, logprob_start_len=-1, top_logprobs_num=5)
    request = Request(
        base_url.rstrip("/") + "/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    start = perf_counter()
    completions = [None for _ in inputs]
    frames = [[] for _ in inputs]
    fields = [{"token_ids": [], "logprobs": [], "top5": []} for _ in inputs]
    with urlopen(request, timeout=timeout) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            received = perf_counter()
            event = raw[5:].strip()
            if event == b"[DONE]":
                break
            packet = json.loads(event)
            if "error" in packet:
                raise RuntimeError("SGLang returned an error for the replay")
            meta = packet.get("meta_info")
            if not meta or "completion_tokens" not in meta:
                continue
            index = packet.get("index") if atomic else 0
            if type(index) is not int or index not in range(len(inputs)):
                raise ValueError("Missing or invalid index for the batched stream event")
            completions[index] = meta
            token_frames = frames[index]
            count = token_frames[-1][1] if token_frames else 0
            total = meta["completion_tokens"]
            if type(total) is not int or not 0 <= total <= limit:
                raise ValueError("Invalid cumulative completion token count")
            if total < count:
                raise ValueError("Cumulative completion token count decreased")
            if total == count:
                continue
            if verify_output:
                delta = total - count
                for name, events in (
                    ("token_ids", packet.get("output_ids")),
                    ("logprobs", meta.get("output_token_logprobs")),
                    ("top5", meta.get("output_top_logprobs")),
                ):
                    previous = fields[index][name]
                    if not isinstance(events, list) or len(events) not in (delta, total):
                        raise ValueError(f"Missing or ambiguous {name} for newly received tokens")
                    if len(events) == total and events[:count] != previous:
                        raise ValueError(f"Cumulative {name} changed previously received output")
                    previous.extend(events[-delta:])
            token_frames.append((received, total))
    reports = []
    for ids, completion, token_frames, values in zip(inputs, completions, frames, fields, strict=True):
        if completion is None or completion.get("prompt_tokens") != len(ids):
            raise ValueError("Missing completion or the server reported a different input length")
        if finish_type(completion.get("finish_reason")) not in ("stop", "length"):
            raise ValueError("The stream did not report a successful terminal reason")
        if len(token_frames) < 2 or token_frames[-1][0] <= token_frames[0][0]:
            raise ValueError("Need more than one token-bearing frame to measure decode speed")
        first, first_count = token_frames[0]
        last, count = token_frames[-1]
        decode_seconds = last - first
        report = {
            "prompt_tokens": len(ids),
            "cached_tokens": completion.get("cached_tokens"),
            "completion_tokens": count,
            "first_frame_tokens": first_count,
            "token_frames": len(token_frames),
            "ttft_seconds": first - start,
            "decode_seconds": decode_seconds,
            "decode_tokens_per_second": (count - first_count) / decode_seconds,
            "request_tokens_per_second": count / (last - start),
            "spec_accept_length": completion.get("spec_accept_length"),
            "finish_reason": completion.get("finish_reason"),
        }
        if verify_output:
            if any(len(value) != count for value in values.values()) or any(type(i) is not int or i < 0 for i in values["token_ids"]):
                raise ValueError("Incomplete verification trace")
            report["output_sha256"] = {key: digest(value) for key, value in values.items()}
        if trace_output:
            report["output_trace_sha256"] = {key: prefix_digests(value) for key, value in values.items()}
        reports.append(report)
    return reports, frames


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prefix_digests(values):
    """Cumulative trace digests for locating divergence without raw output tokens."""
    prefix = sha256()
    result = []
    for value in values:
        record = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        prefix.update(len(record).to_bytes(8, "big"))
        prefix.update(record)
        result.append(prefix.hexdigest())
    return result


def stream(base_url, input_ids, limit, timeout, *, verify_output=False, trace_output=False, frame_times=None):
    reports, frames = stream_requests(base_url, [input_ids], limit, timeout, verify_output=verify_output, trace_output=trace_output)
    if frame_times is not None:
        frame_times.extend(frames[0])
    return reports[0]


def token_inputs(model, records, min_input_tokens):
    tokenizer = None
    if any(record.get("input_ids") is None for record in records):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    inputs = []
    for record in records:
        ids = record.get("input_ids")
        if ids is None:
            options = {**record.get("chat_template_kwargs", {}), "tokenize": True,
                       "add_generation_prompt": True, "return_dict": False}
            ids = tokenizer.apply_chat_template(record["messages"], **options)
        if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("Archive must provide a conversation or valid token IDs")
        if len(ids) < min_input_tokens:
            raise ValueError(f"Archive input has {len(ids)} tokens, below the requested {min_input_tokens}")
        inputs.append(ids)
    return inputs


def input_digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def measure(base_url, model, archive, limit, repeats, timeout, *, verify_output=False, trace_output=False, min_input_tokens=1):
    record = json.loads(Path(archive).read_text(encoding="utf-8-sig"))
    ids, = token_inputs(model, [record], min_input_tokens)
    rows = []
    for index in range(repeats + 1):
        row = stream(base_url, ids, limit, timeout, verify_output=verify_output, trace_output=trace_output)
        rows.append(dict(repetition=index, **row))
    return {
        "input_sha256": input_digest(ids),
        "prompt_tokens": len(ids),
        "max_new_tokens": limit,
        "cold": rows[0],
        "replays": rows[1:],
        "replay_median_decode_tokens_per_second": median(x["decode_tokens_per_second"] for x in rows[1:]),
    }


def overlap_rates(frames_by_request):
    start = max(frames[0][0] for frames in frames_by_request)
    end = min(frames[-1][0] for frames in frames_by_request)
    if end <= start:
        return 0, []
    seconds = end - start
    rates = []
    for frames in frames_by_request:
        initial = max((count for timestamp, count in frames if timestamp <= start), default=0)
        final = max((count for timestamp, count in frames if timestamp <= end), default=0)
        rates.append((final - initial) / seconds)
    return seconds, rates


def measure_batch(base_url, model, archive, parallel, limit, repeats, timeout, *,
                  verify_output=False, trace_output=False, min_input_tokens=1, atomic_admission=False):
    source = Path(archive).read_text(encoding="utf-8-sig")
    try:
        records = json.loads(source)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in source.splitlines() if line.strip()]
    if isinstance(records, dict):
        records = records.get("requests")
    if not isinstance(records, list) or len(records) != parallel:
        raise ValueError("Supply exactly one archive record per concurrent request")
    inputs = token_inputs(model, records, min_input_tokens)
    digests = [input_digest(ids) for ids in inputs]
    if len(set(digests)) != parallel:
        raise ValueError("Each concurrent request must have distinct input token IDs")

    ready = Barrier(parallel)

    def run(ids):
        frames = []
        ready.wait()
        row = stream(base_url, ids, limit, timeout, verify_output=verify_output, trace_output=trace_output, frame_times=frames)
        return row, frames

    phases = []
    with (nullcontext() if atomic_admission else ThreadPoolExecutor(max_workers=parallel)) as workers:
        for index in range(repeats + 1):
            if atomic_admission:
                reports, frames = stream_requests(base_url, inputs, limit, timeout, verify_output=verify_output, trace_output=trace_output)
            else:
                reports, frames = zip(*workers.map(run, inputs), strict=True)
            seconds, rates = overlap_rates(frames)
            phases.append({
                "repetition": index,
                "requests": list(reports),
                "overlap_seconds": seconds,
                "overlap_decode_tokens_per_second": rates,
            })
    return {
        "parallel": parallel,
        "admission": "one_batch" if atomic_admission else "independent_http_requests",
        "input_sha256": digests,
        "max_new_tokens": limit,
        "cold": phases[0],
        "replays": phases[1:],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True, help="Local tokenizer directory")
    parser.add_argument("--archive", required=True, help="Private conversations or input IDs in JSON or JSONL")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--atomic-admission", action="store_true",
                        help="Submit distinct inputs as one pretokenized SGLang batch")
    parser.add_argument("--min-input-tokens", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--verify-output", action="store_true", help="Hash token IDs, logprobs and top-5")
    parser.add_argument("--trace-output", action="store_true",
                        help="Include prefix digests for public/synthetic outputs only; implies --verify-output")
    parser.add_argument("--manifest", type=Path, help="Operator-supplied JSON run manifest (model/runtime/hardware/variant)")
    args = parser.parse_args()
    if min(args.max_new_tokens, args.parallel, args.min_input_tokens, args.repeats, args.timeout) <= 0:
        parser.error("Token limits, parallel requests, repeats, and timeout must be positive")
    if args.atomic_admission and args.parallel < 2:
        parser.error("--atomic-admission requires at least two concurrent requests")
    manifest = None
    if args.manifest:
        from .replay_compare import validate_manifest
        manifest = validate_manifest(json.loads(args.manifest.read_text(encoding="utf-8-sig")))
    options = {"verify_output": args.verify_output or args.trace_output,
               "trace_output": args.trace_output, "min_input_tokens": args.min_input_tokens}
    destination = (args.base_url, args.model, args.archive)
    settings = (args.max_new_tokens, args.repeats, args.timeout)
    if args.parallel == 1:
        report = measure(*destination, *settings, **options)
    else:
        report = measure_batch(*destination, args.parallel, *settings, **options,
                               atomic_admission=args.atomic_admission)
    if manifest is not None:
        report["manifest"] = manifest
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
