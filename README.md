<p align="center">
  <img src="assets/mi210-banner.webp" alt="Illustration of two compute dies connected by copper and blue traces" width="100%">
</p>

<h1 align="center">MI210 Long Context Kernels</h1>
<p align="center">HIP and Triton kernels for long-context speculative decoding in SGLang on AMD Instinct MI210.</p>
<p align="center"><a href="#quick-start">Quick start</a> · <a href="#benchmarks">Benchmarks</a> · <a href="integration/README.md">SGLang patches</a> · <a href="README.zh-CN.md">简体中文</a></p>

| Single-stream decode | Eight streams, per request | 255K-prefix attention |
| :---: | :---: | :---: |
| **122.86 tokens/s** | **24.71–30.57 tokens/s** | **1.07–1.10 ms/layer** |
| [283-token real prompt](results/real-dialogue-single.json) | [58–70 tokens per prompt](results/real-dialogue-eight.json) | [Archived operator replay](results/single-pv-byte-permute.json) |

The serving tests used two MI210s, the original Qwen3.8 27B Huihui AWQ checkpoint, FP8 E4M3 KV, and `TP=2`. The eight-stream deployment supports up to **262,144 context tokens** and passed text and image streaming checks. At around 255K input tokens, the end-to-end decode targets of 100 tokens/s for one stream and 40 tokens/s per stream for eight concurrent requests remain open.

## Quick start

Run the standalone projection check on one `gfx90a` GPU with Linux, ROCm, and ROCm PyTorch. The check uses fixed inputs and requires no model weights. The paired MI210 experiments used ROCm 7.2.4.

```bash
git clone https://github.com/weihaoyang/mi210-longctx.git
cd mi210-longctx
bash scripts/build.sh
python -m mi210_longctx.smoke
```

The test checks exact FP16 output for 6 and 7 rows, one and two accumulation splits, and zero-filled padding. SGLang integration also requires AMD Gluon in Triton. The patches target an experimental SGLang tree with prerequisite changes. See the patch order, flags, and `git apply --check` instructions before assembling a serving build. [Integration guide](integration/README.md)

## Benchmarks

Single-stream cold decode rose from **54.73 to 122.86 tokens/s**. Token IDs, logprobs, and top-5 matched in all four paired runs. Under eight independent requests, higher decode rates came with longer cold waits and output differences. The XGMI-only A/B isolates the communication change. [Single-stream data](results/real-dialogue-single.json) · [Eight-stream data](results/real-dialogue-eight.json) · [XGMI data](results/batch-verify-tp2-real-dialogues.json)

<details>
<summary>Full A/B table, cold-cache TTFT, and output parity</summary>

| Workload | Control | Candidate | Evidence |
| --- | ---: | ---: | --- |
| One real conversation, 283 input tokens, cold cache, with logprobs | 54.73 tokens/s | **122.86 tokens/s** | [Single-stream replay](results/real-dialogue-single.json) |
| Eight independent HTTP requests, 58–70 input tokens each, per stream during shared decode | 8.17–10.67 tokens/s | **24.71–30.57 tokens/s** | [Eight-stream replay](results/real-dialogue-eight.json) |
| Eight short requests admitted together, median per stream, RCCL → XGMI only | 27.22–28.00 tokens/s | **28.99–29.53 tokens/s** | [First three paired rounds and full results](results/batch-verify-tp2-real-dialogues.json) |

- **Single stream.** One cold run and three warm replays matched token IDs, logprobs, and top-5 exactly. The optimized warm replays decoded at 126.67–127.38 tokens/s. [Single-stream replay](results/real-dialogue-single.json)
- **Eight independent streams.** Cold time to first token increased from 2.99–3.21 s to 17.49–18.87 s. Across 32 before/after pairs, 5 matched token IDs and none matched logprobs or top-5 exactly. Prefill grouping varied between runs. [Eight-stream replay](results/real-dialogue-eight.json)
- **Communication-only A/B.** With all eight requests admitted as one batch, XGMI matched all 32 across-variant pairs on token IDs, logprobs, and top-5. Cold repeats within each variant still differed in logprobs and top-5 on two of eight streams. The result file includes the slower fourth RCCL round. [RCCL vs. XGMI replay](results/batch-verify-tp2-real-dialogues.json)

</details>

## What changed on gfx90a

- **AWQ projections.** Striped HIP kernels for 6–7 verification rows. Weighted seven-row projection time fell from 14.71 to 9.80 ms. [Measurements](results/operators.json)
- **Long-context attention.** Packed FP8 keys, head-banded QK, ordered FP32 PV accumulation, and a folded FP16 value view at a selected layer. [255K-prefix replay](results/single-pv-byte-permute.json)
- **Gated DeltaNet.** Record FP32 gates and replay accepted BF16 states. The eight-stream path freed 1.94 GiB of scratch per GPU across 48 layers. [Measurements](results/compact-gdn-and-pv.json)
- **TP2 communication.** Capture FP16 XGMI reduction in the HIP graph. The 56-row producer, reduction, and consumer dropped from about 51 to 32 µs. [Measurements](results/batch-verify-tp2-ar.json)

<details>
<summary>Graph capture, FP8 prefill, and fusion results</summary>

The integration also regenerates prefix metadata inside the HIP graph so a graph captured at length 1 can replay a 254,979-token prefix with zero mismatched FP16 elements on both ranks. An exact FP8 cache-write path covers up to 4,096 prefill positions when the supported layout is active. [Graph regression](results/graph-capture-reset.json) · [Integration notes](integration/README.md)

The repository keeps the slower experiments alongside the selected paths. Fusing QK and PV preserved exact outputs in 96 cases, yet took 2.34–2.35 ms per layer against 1.07–1.10 ms for the separate path on the same near-full-window fixture. [Fusion replay](results/single-qk-pv-fusion.json)

</details>

## Replay real conversations

Run from the repository root against the native streaming `/generate` route of a local test instance. Use an authorized replay archive containing `messages` or `input_ids`. For `messages`, install `transformers` in the client environment and pass the same local tokenizer used by the server.

```bash
python -m mi210_longctx.dialogue_speed \
  --base-url http://127.0.0.1:30000 \
  --model /path/to/local/tokenizer \
  --archive /path/to/private-conversation.json \
  --verify-output
```

For eight near-full-window streams, supply exactly eight distinct approved requests in a JSON array, a `requests` object, or JSONL. Set `--parallel 8 --min-input-tokens 250000` and check the reported input lengths and the available KV capacity. The default dispatch sends independent HTTP requests. `--atomic-admission` sends all eight to SGLang as one batch to study scheduling.

The report separates time to first token (TTFT), decode rate after the first token-bearing SSE frame, and whole-request rate. The overlap rate counts each request's tokens only within the interval where all eight streams are decoding. A normal nonempty response received in one frame (or tied receive timestamps) retains its hashes and client latency; its decode rate is null, not zero. Rate medians report measurable sample counts, and missing shared decode windows cannot pass the throughput gate. Check `cached_tokens` to distinguish a cold request from a replay with prefix hits. For a cold A/B, clear the cache before each measured cold run. `--verify-output` hashes token IDs, logprobs, and top-5 outputs for comparison across runs. [Replay client](mi210_longctx/dialogue_speed.py)

## Reproducible A/A and A/B protocol

See [the reproducible benchmark protocol](docs/REPRODUCIBLE_BENCHMARK.md) for deterministic public synthetic inputs, declared execution manifests, first-divergence diagnostics and an exact-output CLI gate. The CPU tests validate the replay tooling; the historical GPU results above remain unchanged.

## Contributing

For a performance report or patch, include the GPU and ROCm versions, SGLang revision, TP size, input length, cache hits, concurrency, and paired timings. For a kernel change, include the output comparison and the shapes it covers. Keep conversation contents private and share measurements and match counts.

Released under Apache-2.0. SGLang attribution is recorded in the notice. [License](LICENSE) · [Notice](NOTICE)

### Native build reproducibility

The public AWQ streaming and code-pair libraries can also be rebuilt with
`bash scripts/build_wide.sh`. Both matched the archived runtime binaries by
SHA-256 in an isolated ROCm 7.2.4 build (no GPU workload).
[Build receipt](results/native-build-reproduction.json) ·
[Acceptance protocol](docs/REPRODUCIBLE_BENCHMARK.md)

### Independent single-GPU AWQ code-pair check

On one otherwise idle MI210 (ROCm 7.2.4), two independent synthetic runs of the 8×8704 by 8704×5120 projection passed the host packing oracle, exact FP16 baseline/candidate comparison, zero-padding check, and the seven-row analytical reference. Median device time was 44.56→38.80 µs and 44.24→39.20 µs (12.9% and 11.4% lower latency), with packing measured separately. The first analytical check failed on 960 signed-zero bits only; the expected zero-weight columns were corrected to match accumulation from +0, without relaxing bit equality. [Raw samples and failure record](results/awq-codepair-independent-gpu.json). Run with `python -m mi210_longctx.codepair_smoke --build-dir build/wide --iterations 10` after building the native libraries. These are hot synthetic operator timings, not full-model throughput or parity.

In a separate, untimed ROCm 7.2.4 profiler run, the same standalone fixture dispatched the unpaired and paired projection symbols eight times each and the packing symbol seven times. All 23 target dispatches correlate to HIP launch records in one process; the output remains bit-exact. [Trace receipt and raw-artifact hashes](results/awq-codepair-standalone-dispatch.json). This establishes standalone native dispatch, not integrated SGLang per-rank execution or a new speed measurement. See the [integrated dispatch gate](docs/DISPATCH_DIAGNOSTIC.md).
