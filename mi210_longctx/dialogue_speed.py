"""Measure received tokens from SGLang's streaming /generate endpoint."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import monotonic
from urllib.request import Request, urlopen


def stream(base_url, input_ids, limit, timeout, *, verify_output=False):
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


def measure(base_url, model, archive, limit, repeats, timeout, *, verify_output=False):
    from transformers import AutoTokenizer

    record = json.loads(Path(archive).read_text(encoding="utf-8-sig"))
    ids = record.get("input_ids")
    if ids is None:
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
        ids = tokenizer.apply_chat_template(
            record["messages"], tokenize=True, add_generation_prompt=True, return_dict=False,
            **record.get("chat_template_kwargs", {}),
        )
    if not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Archive must provide a conversation or valid token IDs")
    rows = []
    for index in range(repeats + 1):
        row = stream(base_url, ids, limit, timeout, verify_output=verify_output)
        rows.append(dict(repetition=index, **row))
    return {
        "input_sha256": sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
        "prompt_tokens": len(ids),
        "max_new_tokens": limit,
        "cold": rows[0],
        "replays": rows[1:],
        "replay_median_decode_tokens_per_second": median(x["decode_tokens_per_second"] for x in rows[1:]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True, help="Local tokenizer directory")
    parser.add_argument("--archive", required=True, help="Private JSON with messages or input_ids")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--verify-output", action="store_true", help="Hash token IDs, logprobs and top-5")
    args = parser.parse_args()
    if min(args.max_new_tokens, args.repeats, args.timeout) <= 0:
        parser.error("Token limit, repeats, and timeout must be positive")
    print(json.dumps(measure(args.base_url, args.model, args.archive, args.max_new_tokens,
                             args.repeats, args.timeout, verify_output=args.verify_output),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
