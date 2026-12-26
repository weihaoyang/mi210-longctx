# MI210 Long Context Kernels

[简体中文](README.zh-CN.md) · [SGLang integration](integration/README.md) · [Benchmark data](results/) · [Apache-2.0](LICENSE)

HIP and Triton kernels for long-context speculative decoding on AMD Instinct MI210. The project targets the work SGLang does to verify several candidate tokens at once on `gfx90a`, from AWQ projections and FP8 KV access to recurrent-state updates and two-GPU communication.

**2.24× the single-stream decode rate** on a 283-token real conversation, with identical token IDs, logprobs, and top-5 outputs in four paired runs. On eight independent short requests, the optimized path delivered **24.71–30.57 tokens/s per request** while all eight streams were decoding. [Single-stream data](results/real-dialogue-single.json) · [Eight-stream data](results/real-dialogue-eight.json)

## Benchmark results

The serving tests paired the original Qwen3.8 27B Huihui AWQ checkpoint with FP8 E4M3 KV on two MI210s using tensor parallelism (`TP=2`). Each row has its own control and workload.

| Workload | Control | Candidate | Evidence |
| --- | ---: | ---: | --- |
| One real conversation, 283 input tokens, cold cache, with logprobs | 54.73 tokens/s | **122.86 tokens/s** | [Single-stream replay](results/real-dialogue-single.json) |
| Eight independent HTTP requests, 58–70 input tokens each, per stream during shared decode | 8.17–10.67 tokens/s | **24.71–30.57 tokens/s** | [Eight-stream replay](results/real-dialogue-eight.json) |
| Eight short requests admitted together, median per stream, RCCL → XGMI only | 27.22–28.00 tokens/s | **28.99–29.53 tokens/s** | [First three paired rounds and full results](results/batch-verify-tp2-real-dialogues.json) |

- **Single stream.** One cold run and three warm replays matched token IDs, logprobs, and top-5 exactly. The optimized warm replays decoded at 126.67–127.38 tokens/s. [Single-stream replay](results/real-dialogue-single.json)
- **Eight independent streams.** Cold time to first token increased from 2.99–3.21 s to 17.49–18.87 s. Across 32 before/after pairs, 5 matched token IDs and none matched logprobs or top-5 exactly. Prefill grouping varied between runs. [Eight-stream replay](results/real-dialogue-eight.json)
- **Communication-only A/B.** With all eight requests admitted as one batch, XGMI matched all 32 across-variant pairs on token IDs, logprobs, and top-5. Cold repeats within each variant still differed in logprobs and top-5 on two of eight streams. The result file includes the slower fourth RCCL round. [RCCL vs. XGMI replay](results/batch-verify-tp2-real-dialogues.json)

The eight-stream production profile has been deployed with a 262,144-token context limit. Text and image streaming passed deployment checks. At roughly 255K input tokens, the public evidence covers archived attention operators. End-to-end decode targets of 100 tokens/s for one stream and 40 tokens/s per stream for eight concurrent requests remain open at that length.

## What changed on gfx90a

| Path | Implementation | Measured result |
| --- | --- | --- |
| AWQ projections | HIP kernels for 6–7 verification rows, with striped inputs and FP32 accumulation | Seven-row projection time fell from 14.71 to 9.80 ms, weighted by calls. [Data](results/operators.json) |
| Long-context attention | Packed FP8 keys, head-banded QK, ordered FP32 PV accumulation, and a folded FP16 value sidecar for a selected layer | At a 255,106-token prefix, the selected single-stream QK, PV, and merge path took about 1.07–1.10 ms per layer in archived operator replay. [Data](results/single-pv-byte-permute.json) |
| Gated DeltaNet (GDN) | Record FP32 gates and replay accepted BF16 states to shrink speculation scratch buffers | The eight-stream path freed about 1.94 GiB per GPU across 48 layers. [Data](results/compact-gdn-and-pv.json) |
| TP2 reduction | Captured FP16 XGMI collective for 14, 28, 42, or 56 rows | The 56-row producer, reduction, and consumer ran in 31.76–32.04 µs vs. 50.90–51.06 µs with RCCL. [Data](results/batch-verify-tp2-ar.json) |

The integration also regenerates prefix metadata inside the HIP graph so a graph captured at length 1 can replay a 254,979-token prefix with zero mismatched FP16 elements on both ranks. An exact FP8 cache-write path covers up to 4,096 prefill positions when the supported layout is active. [Graph regression](results/graph-capture-reset.json) · [Integration notes](integration/README.md)

The repository keeps the slower experiments alongside the selected paths. Fusing QK and PV preserved exact outputs in 96 cases, yet took 2.34–2.35 ms per layer against 1.07–1.10 ms for the separate path on the same near-full-window fixture. [Fusion replay](results/single-qk-pv-fusion.json)

## Build and run the kernel smoke test

Use Linux with a `gfx90a` ROCm toolchain and ROCm PyTorch. The dual-MI210 experiments used ROCm 7.2.4. The smoke test needs one GPU and uses fixed inputs without loading model weights.

```bash
git clone https://github.com/weihaoyang/mi210-longctx.git
cd mi210-longctx
bash scripts/build.sh
python -m mi210_longctx.smoke
```

The test checks exact FP16 output for 6 and 7 rows, one and two accumulation splits, and zero-filled padding. SGLang integration also requires AMD Gluon in Triton. The patches target an experimental SGLang tree with prerequisite changes. See the patch order, flags, and `git apply --check` instructions before assembling a serving build. [Integration guide](integration/README.md)

## Measure your own SGLang instance

Run from the repository root against the native streaming `/generate` route of a local test instance. Use an authorized replay archive containing `messages` or `input_ids`. For `messages`, install `transformers` in the client environment and pass the same local tokenizer used by the server.

```bash
python -m mi210_longctx.dialogue_speed \
  --base-url http://127.0.0.1:30000 \
  --model /path/to/local/tokenizer \
  --archive /path/to/private-conversation.json \
  --verify-output
```

For eight near-full-window streams, supply exactly eight distinct approved requests in a JSON array, a `requests` object, or JSONL. Set `--parallel 8 --min-input-tokens 250000` and check the reported input lengths and the available KV capacity. The default dispatch sends independent HTTP requests. `--atomic-admission` sends all eight to SGLang as one batch to study scheduling.

The report separates time to first token (TTFT), decode rate after the first token-bearing SSE frame, and whole-request rate. The overlap rate counts each request's tokens only within the interval where all eight streams are decoding. Check `cached_tokens` to distinguish a cold request from a replay with prefix hits. For a cold A/B, clear the cache before each measured cold run. `--verify-output` hashes token IDs, logprobs, and top-5 outputs for comparison across runs. [Replay client](mi210_longctx/dialogue_speed.py)

## Reproducible A/A and A/B protocol

See [the reproducible benchmark protocol](docs/REPRODUCIBLE_BENCHMARK.md) for deterministic public synthetic inputs, declared execution manifests, first-divergence diagnostics and an exact-output CLI gate. The CPU tests validate the replay tooling; the historical GPU results above remain unchanged.

## Contributing

For a performance report or patch, include the GPU and ROCm versions, SGLang revision, TP size, input length, cache hits, concurrency, and paired timings. For a kernel change, include the output comparison and the shapes it covers. Keep conversation contents private and share measurements and match counts.

Released under Apache-2.0. SGLang attribution is recorded in the notice. [License](LICENSE) · [Notice](NOTICE)
