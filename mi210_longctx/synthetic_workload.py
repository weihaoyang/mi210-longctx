"""Generate public synthetic pretokenized workloads using a local model tokenizer.

These cases measure runtime behavior, not model quality on natural conversations.
"""
import argparse
import json
from pathlib import Path


def generate(encode, input_tokens, parallel):
    if input_tokens <= 0 or parallel <= 0:
        raise ValueError("Length and concurrency must be positive")
    records = []
    tail = encode("\nTask: report the checksum patterns and explain the synthetic log.\n")
    for slot in range(parallel):
        head = encode(f"Synthetic benchmark stream {slot}. Fictional experiment records:\n")
        body = encode("".join(
            f"sample={i}; value={(i * 37 + slot * 11) % 997}; status=OK; measurement=synthetic\n"
            for i in range(64)
        ))
        remaining = input_tokens - len(head) - len(tail)
        if remaining < 1 or not body:
            raise ValueError("Input length cannot hold the synthetic prefix and suffix")
        filler = (body * ((remaining + len(body) - 1) // len(body)))[:remaining]
        records.append({"input_ids": head + filler + tail})
    if len({tuple(x["input_ids"]) for x in records}) != parallel:
        raise ValueError("Tokenizer did not preserve independent stream identities")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local tokenizer directory")
    parser.add_argument("--input-tokens", type=int, required=True)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    records = generate(lambda text: tokenizer.encode(text, add_special_tokens=False), args.input_tokens, args.parallel)
    result = records[0] if args.parallel == 1 else {"requests": records}
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, separators=(",", ":"))
        handle.write("\n")


if __name__ == "__main__":
    main()
