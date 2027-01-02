# Reproducible inference portfolio: acceptance protocol

The checked-in results are historical measurements, not a fresh run of this
benchmark client. The strongest current result is the paired short single-stream
replay (54.73 → 122.86 decode tokens/s, 4/4 matching); the eight-stream
multi-optimization path is not an exact-output result (5/32 token-ID matches,
0/32 logprob/top-5 matches; cold TTFT rose). A 255K archived operator replay is
not an end-to-end 255K throughput measurement. Keep those distinctions.

## 0. Check accelerator availability without allocating memory

On a Linux MI210 host, the read-only preflight checks the ROCm process-to-device
mapping, per-card VRAM, physical UUID, gfx90a identity and one-hop XGMI topology.
It requires at least two stable observations and excludes reserved devices:

```bash
python -m mi210_longctx.gpu_preflight --exclude-uuid GPU-REPLACE_WITH_RESERVED_UUID
```

Pass every reserved UUID separately. Exit 1 means no stable idle pair; an error
means the inventory could not be verified. Neither is permission to launch.
An idle snapshot is not a reservation; coordinate with the host owner and
recheck both devices, available system memory, and dedicated ports immediately
before launch. Never clear a production cache or stop another workload to
obtain an experimental slot.

## 1. Freeze a public synthetic workload

Use the local tokenizer already installed on the serving machine. No private
dialogue or credentials are needed. Synthetic raw token IDs stress a runtime;
they do not measure real-world task accuracy. Use a separate public quality
suite to make quality claims.

```bash
python -m mi210_longctx.synthetic_workload --model /path/to/tokenizer \
  --input-tokens 4096 --parallel 8 --output workload.json
```

Recommended exact-length sweeps: 283, 4096, 32768, 131072, 250000 raw input
tokens at concurrency 1/2/4/8, subject to available KV capacity. Synthetic
streams are distinct, deterministic and mechanically generated. For a
2,016,512-token pool, eight disjoint 250,000-token inputs plus 256 output
tokens each consume at least 2,002,048 tokens (14,464 headroom); eight
255,106-token inputs alone exceed the pool. This is arithmetic, not proof of
admission: block alignment, reserved slots, speculative workspace, prefixes,
scheduler behavior and other requests can change actual capacity. Measure
available capacity and admission on an isolated server. Do not use the
production service to flush caches or run oversized experiments.

## 2. Record the experiment identities

Create two JSON manifests with exactly the same base and different variant.
Use actual immutable model, tokenizer and engine revisions, and include
additional base fields for kernel build and all fixed execution parameters.
The client does not verify remote identities itself: these are declarations
by the operator, not attestation. Example only (replace the placeholders):

```json
{
  "base": {
    "engine_revision": "PIN_ACTUAL_SGLANG_BASE_AND_PATCHSET",
    "model_revision": "PIN_ACTUAL_WEIGHT_MANIFEST",
    "tokenizer_revision": "PIN_ACTUAL_TOKENIZER_MANIFEST",
    "hardware": "2x MI210 gfx90a",
    "rocm": "7.2.4",
    "tp": 2,
    "kv_dtype": "fp8_e4m3",
    "context_capacity": 262144,
    "kernel_build": "PIN_ACTUAL_BINARY_MANIFEST",
    "sampling": "greedy",
    "fixed_options": "RECORD_CAPTURE_SHAPES_AND_OTHER_FLAGS"
  },
  "variant": {"name": "control", "collective": "RCCL"}
}
```

Run control A/A first with identical configs to identify baseline
non-repeatability; then candidate B/B and A/B. Keep the same input IDs,
GPU/driver/model/precision, sampling, request order, parallel/admission mode
and output budget. Change only one independent factor (for example XGMI versus
RCCL). For cold passes, flush the cache only on a dedicated test server before
each receipt and require observed cached_tokens == 0 on every stream.
The first measured phase is called cold by the client; use
`--require-cold-first` to reject nonzero or missing cache counts. Subsequent phases are replays, not guaranteed
cache hits. Empty KV is not equivalent to a fresh process. Historical atomic
eight-request RCCL/XGMI comparisons matched all 32 cross-variant pairs but
only 6/8 logprob/top-5 outputs on the cold self-repeat within each variant.
Separate process-first requests (launch a new isolated process) from a
warmed process with KV cleared. Use one-pass receipts (`--repeats 0`) for
each distinct process state. Test A/A and B/B separately in each state before
alternating A/B; capture the scheduler's actual groups in the server-side
receipt because the client admission mode alone cannot demonstrate grouping.
The process-state declaration is operator-supplied, not remote attestation.
Record actual engine/kernel revision in each variant when the
build itself changes, using an identical base and clearly declaring the diff.

## 3. Verify output and measure performance together

```bash
python -m mi210_longctx.dialogue_speed --base-url http://127.0.0.1:30000 \
  --model /path/to/tokenizer --archive workload.json --parallel 8 \
  --max-new-tokens 256 --atomic-admission --require-cold-first --trace-output \
  --repeats 0 --process-state warmed-process \
  --manifest control.json > control-receipt.json
# Switch ONLY the declared experimental factor in the isolated server.
python -m mi210_longctx.dialogue_speed --base-url http://127.0.0.1:30000 \
  --model /path/to/tokenizer --archive workload.json --parallel 8 \
  --max-new-tokens 256 --atomic-admission --require-cold-first --trace-output \
  --repeats 0 --process-state warmed-process \
  --manifest candidate.json > candidate-receipt.json
python -m mi210_longctx.replay_compare control-receipt.json candidate-receipt.json --require-exact --require-known-process-state
```

For a formal KV-empty acceptance, collect four independent one-pass receipts
(`a1.json`, `a2.json`, `b1.json`, `b2.json`) with the same declared process
state, the same fixed configuration, and separately verified zero cached
tokens. Run the matrix gate:

```bash
python -m mi210_longctx.replay_matrix a1.json a2.json b1.json b2.json
```

It rejects duplicate request-start timestamps and changed self-repeat
manifests, and exits nonzero if **either self-repeat** or either cross-variant
pair differs. In particular, exact A1/B1 and A2/B2 matches do not excuse
A1/A2 or B1/B2 differences. Distinct client timestamps help catch accidental
receipt reuse; they do not attest process identity. Run one matrix per process
state and capture actual scheduler grouping independently.

The comparator rejects mismatched base manifests, input identities, concurrency,
admission modes, phase counts, process-state declarations and cache counts; normal terminal reasons are
required. It reports exact token IDs, logprobs and top-5 serialized-output
digest agreement, and (with opt-in synthetic trace) first differing token
position separately for each field. Every provided trace must have valid
digests and the declared number of token entries; two provided traces must
agree with whole-output digest equality in both directions. This detects
contradictory receipts, not a forged internally consistent receipt. Prefix
hashes are cumulative, not cryptographic anonymity: do not publish traces
or raw private dialogue.
A matching serialization is not proof of bitwise tensor parity, nor a task
quality metric. An output mismatch cannot become an exact match just because
throughput is faster. Phase summaries separate TTFT and per-request decode
and time to last token (TTLT) as well as whole-request rate. Client request-start
UTC timestamps and first-frame token counts are captured separately. Do not mix single-stream, per-stream, and aggregate
throughput; use the existing overlap rate for eight independent streams.
For speedup comparison also require matching completion lengths and termination.
Report the full distribution/negative results, not only best runs.

## 4. First divergent token and next optimization

- A/A failure: establish deterministic baseline and capture around the first
  mismatching field; do not attribute difference to the candidate.
- B/B failure: isolate candidate nondeterminism before claiming A/B parity.
- A/A and B/B pass, A/B failure: bisect the candidate change (prefill/KV
  write, ordered GDN, QK/PV, collective, scheduler/capture), then compare token
  ID/score trace and appropriate layer tensors at the first divergence.
  Top-1 versus runner-up margin, acceptance traces and exact buffer
  comparisons are useful additional evidence if exposed by the runtime.
- A/B exact: compare end-to-end TTFT, decode throughput, memory and p50/p95
  latency on the same inputs and the same number of complete requests. Keep
  modes such as no speculation, control speculation and single-factor
  candidate separate. Require the candidate to improve the stated workload
  without hiding regressions. Longer context and concurrency remain separate
  gates.

The next end-to-end milestones are public synthetic/authorized replay at
250K, single-stream 100 tokens/s and eight-stream 40 tokens/s/stream,
with matched outputs under explicitly defined conditions. Neither target is
currently proven. Keep upstream integration reproducible: freeze the complete
base SGLang revision and prerequisite patches, build from a clean tree, and
reproduce the receipt; these remain work items for this repository.

For a source-backed breakdown of the verifier bottlenecks and the 100 token/s
iteration budget, see [Near-window decode budget](NEAR_WINDOW_BUDGET.md).

## 5. CPU acceptance

```bash
pytest -q
python scripts/verify_receipts.py
python -m unittest discover -s tests -v
```

`verify_receipts.py` (or `python -m mi210_longctx.verify_receipts`) audits all
checked-in receipts, README/table numeric claims, SHA-256 provenance pins,
short-streaming null-decode-rate invariants, and CPU AWQ gate/code-pair layout
references in under two seconds on a CPU laptop. The tests also include a real localhost HTTP SSE fixture, A/B CLI success/failure,
cumulative/delta frames, premature DONE, aborts, missing batch completion,
rewritten prefix, changed cache/input/manifest, and synthetic exact length.
They validate evidence collection, not GPU performance. Build and GPU tests
need an isolated Linux ROCm environment. Do not claim new measurements from
the CPU fixture.

## 6. Rebuild the public AWQ streaming and code-pair libraries

On Linux with ROCm 7.2.4 (HIP 7.2.53211, AMD Clang 22.0.0git), run:

```bash
HIPCC=/opt/rocm/bin/hipcc bash scripts/build_wide.sh
(cd build/wide && sha256sum -c binaries.sha256)
```

The build compiles the two published gfx90a implementations serially and writes
source hashes, binary hashes and the compiler identity. It does not issue a GPU
workload or install into a serving environment. A recorded isolated rebuild of
both public libraries matched their archived runtime binaries byte-for-byte
by SHA-256. See [the build receipt](../results/native-build-reproduction.json).
The build uses relative source/output names in an isolated directory: an absolute
output pathname changed the ELF dynamic symbol tables and HIP fatbin even though
the host .text section was identical. A one-factor code-pair rebuild confirmed
two relative-output repetitions matched the archived binary, whereas an absolute
output did not. Preserve the failed attempt as an explicit negative control.
The build receipt does not establish that all other native extensions or the
complete SGLang patch stack are independently reproducible. GPU correctness
and performance remain separate gates.

## 7. Model-free code-pair operator check

After building the wide native libraries, expose **exactly one idle** gfx90a
device and run:

```bash
ROCR_VISIBLE_DEVICES=GPU-REPLACE_WITH_EXCLUSIVE_UUID   python -m mi210_longctx.codepair_smoke --build-dir build/wide
```

The CPU oracle independently permutes the eight INT4 nibbles and checks the
legacy and paired consumers, including all 128 position/value basis patterns,
4,096 deterministic random words, and a negative control. The GPU fixture
checks all 5,570,560 packed words, compares the original and paired down
projection with identical split/prefetch/tiling options, and checks uniform
columns against an analytical FP16 reference and seven-row zero padding. Only
after parity does it alternate timing of the two projections and report
conversion cost separately. No model weights are needed. CPU oracle tests
prove the transformation logic, not the compiled HIP implementation; a new
GPU run is still required before accepting or reporting any fresh speedup.

Before making a serving optimization claim, also follow the [untimed dispatch diagnostic](DISPATCH_DIAGNOSTIC.md): matching tokens do not prove the candidate kernel actually ran.

### Vary group scales and zero points

Add `--heterogeneous-metadata` to the operator command to exercise all 16
zero points and three dyadic scales across the 68 groups and 5,120 columns.
The uniform-code seven-row fixture is checked against an independent CPU
FP32 grouped dot sum converted to FP16; the mixed-code eight-row fixture
compares both native kernels bit-for-bit. These checks are separate from the
existing fixed-metadata timing loop. A guarded single-MI210 run passed all
checks; the initial outer guard failed on PID inventory churn and was excluded
before the successful repeat. See [receipt](../results/awq-codepair-heterogeneous-metadata.json).
This is not integrated model or multi-rank parity.

## 8. Fused gate/up operator functional reproduction

After building the original projection/gate libraries with `scripts/build.sh`,
run the additional check on one exclusive gfx90a device:

```bash
python -m mi210_longctx.gate8_smoke --library build/libgate8.so
```

It compares the three gate layout variants at 8 by 5,120 by 8,704,
with varying group/side/column quantization metadata. The CPU calculation
rounds gate and up independently to FP16 before evaluating SiLU times up.
The archived library and a fresh isolated compilation of the public gate
source both produced exact variant-to-variant FP16 bits and zero FP16 ULP
error against the CPU reference (zero-sign-equivalent). Their binaries had
different SHA-256 hashes, so this is functional, not bytewise, reproduction.
The fixture uses uniform codes within each quantization group and therefore
does not establish arbitrary within-group permutation correctness or any
end-to-end speedup. [Run receipt](../results/awq-gate8-independent-gpu.json).

In a separate empty build directory, the unmodified public `scripts/build.sh`
also compiled both original libraries. The original `smoke.py` passed all four
6/7-row and 1/2-split checks, and the newly built gate library passed all three
variants of the additional test. [Clean quick-start receipt](../results/public-quickstart-independent-gpu.json).
These are standalone functional results; the full serving build and performance
gate are separate.
