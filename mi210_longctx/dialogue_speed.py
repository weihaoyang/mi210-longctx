"""Measure received tokens from SGLang's streaming /generate endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from threading import Barrier
from time import monotonic
from urllib.request import Request, urlopen


def stream(base_url, input_ids, limit, timeout, *, verify_output=False, frame_times=None):
    payload = {
        "input_ids": input_ids,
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
    start = monotonic()
    first = last = None
    first_count = count = 0
    frames = 0
    completion = None
    ended = False
    fields = {"token_ids": [], "logprobs": [], "top5": []}
    with urlopen(request, timeout=timeout) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            received = monotonic()
            event = raw[5:].strip()
            if event == b"[DONE]":
                ended = True
                break
            packet = json.loads(event)
            if "error" in packet:
                raise RuntimeError("SGLang returned an error for the replay")
            meta = packet.get("meta_info")
            if not meta or "completion_tokens" not in meta:
                continue
            completion = meta
            total = meta["completion_tokens"]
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
                    if not isinstance(events, list) or len(events) < delta:
                        raise ValueError(f"Missing {name} for the newly received tokens")
                    fields[name].extend(events[-delta:])
            if first is None:
                first, first_count = received, total
            count, last = total, received
            if frame_times is not None:
                frame_times.append((received, total))
            frames += 1
    if completion is None or first is None or completion["prompt_tokens"] != len(input_ids):
        raise ValueError("Missing completion or the server reported a different input length")
    if not ended and not completion.get("finish_reason"):
        raise ValueError("The stream closed before reporting a finished request")
    decode_seconds = last - first
    if frames < 2 or decode_seconds <= 0:
        raise ValueError("Need more than one token-bearing frame to measure decode speed")
    return {
        "prompt_tokens": len(input_ids),
        "cached_tokens": completion.get("cached_tokens"),
        "completion_tokens": count,
        "first_frame_tokens": first_count,
        "token_frames": frames,
        "ttft_seconds": first - start,
        "decode_seconds": decode_seconds,
        "decode_tokens_per_second": (count - first_count) / decode_seconds,
        "request_tokens_per_second": count / (last - start),
        "spec_accept_length": completion.get("spec_accept_length"),
        "finish_reason": completion.get("finish_reason"),
        **({"output_sha256": {
            key: sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            for key, values in fields.items()
        }} if verify_output else {}),
    }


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


def measure(base_url, model, archive, limit, repeats, timeout, *, verify_output=False, min_input_tokens=1):
    record = json.loads(Path(archive).read_text(encoding="utf-8-sig"))
    ids, = token_inputs(model, [record], min_input_tokens)
    rows = []
    for index in range(repeats + 1):
        row = stream(base_url, ids, limit, timeout, verify_output=verify_output)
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
                  verify_output=False, min_input_tokens=1):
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
        row = stream(base_url, ids, limit, timeout, verify_output=verify_output, frame_times=frames)
        return row, frames

    phases = []
    with ThreadPoolExecutor(max_workers=parallel) as workers:
        for index in range(repeats + 1):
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
    parser.add_argument("--min-input-tokens", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--verify-output", action="store_true", help="Hash token IDs, logprobs and top-5")
    args = parser.parse_args()
    if min(args.max_new_tokens, args.parallel, args.min_input_tokens, args.repeats, args.timeout) <= 0:
        parser.error("Token limits, parallel requests, repeats, and timeout must be positive")
    options = {"verify_output": args.verify_output, "min_input_tokens": args.min_input_tokens}
    destination = (args.base_url, args.model, args.archive)
    settings = (args.max_new_tokens, args.repeats, args.timeout)
    if args.parallel == 1:
        report = measure(*destination, *settings, **options)
    else:
        report = measure_batch(*destination, args.parallel, *settings, **options)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
