# Diagnostic dispatch gate (separate from performance and output parity)

An exact serialized replay matrix can pass when both processes run the same
fallback. Before interpreting a serving speedup, establish which route was
actually executed. The following is a protocol and CPU evidence checker, not a
new hardware measurement.

## One experimental factor at a time

* For the current isolated batch-verify A/B, keep AWQ configuration fixed and
  toggle only `SGLANG_GFX90A_BATCH_VERIFY_TP2_AR` (0 / 1). For actual scheduled
  contiguous FP16 verification rows 14/28/42/56 on the same TP2 ranks, identify
  the RCCL fallback in A and native staged/registered TP2 collective in B.
  The patch's rows=56 capture log is useful but alone is not execution proof:
  startup graph capture is not a request-time graph replay. Verify the relevant
  execution or replay using synchronized profiler evidence, not startup logs.
* Separately, to test integrated AWQ code-pair dispatch, keep the collective
  flag fixed and set `SGLANG_GFX90A_AWQ_INPLACE_CODES_LIB` empty / pinned
  library. Match the actual per-projection shape and activation representation.
  Observe each eligible down-projection layer (8704, 5120, 32, 2) being
  transformed once per fresh load in B and zero times in A. Identify native
  paired projection launches on both ranks during the request (the native
  projection template has the paired-code argument; verify symbol/library
  identity against the installed build). The integrated unpaired fallback is
  not the method-6 standalone microbenchmark baseline. An altered quantized
  layout or a dequantization fallback alone is not paired-native dispatch.

Use the installed profiler version's supported kernel/HIP tracing options.
Keep profiler runs short, isolated, and separate from unprofiled latency runs.
Capture actual scheduler row counts, rank/PID and process creation identity
(e.g. Linux process start ticks), device UUID, loaded build and effective flags.
Retain the original per-rank raw trace, hash it, and inspect the timeline
(correlation to the intended request and actual launch/replay, not warm-up).
Match model/inputs/fixed options for both runs. Do not infer route from
environment flags or performance. Never profile or restart production.

Normalize the inspected observations into two JSON receipts, retaining the
raw artifacts separately. The `observations` are only the comparable diagnostic
operations at eligible rows, not every operation in the model. Both ranks must
show the intended route. A candidate using unchanged fallback must fail even
if its tokens, logprobs and top-5 are identical.

Example **synthetic schema**, not a measurement:

```json
{
  "experiment": "batch-verify",
  "variant": "control",
  "timed": false,
  "workload_sha256": "<actual SHA-256>",
  "effective_flags": {
    "SGLANG_GFX90A_BATCH_VERIFY_TP2_AR": "0",
    "<all fixed runtime flags>": "<observed>"
  },
  "ranks": [
    {
      "rank": 0, "uuid": "<physical GPU UUID>", "pid": 123,
      "process_start_ticks": 456,
      "loaded_build_sha256": "<actual common loaded build digest>",
      "trace_sha256": "<actual raw trace digest>",
      "observations": [{"rows": 56, "route": "rccl"}]
    },
    {
      "rank": 1, "uuid": "<distinct physical GPU UUID>", "pid": 124,
      "process_start_ticks": 457,
      "loaded_build_sha256": "<actual common loaded build digest>",
      "trace_sha256": "<actual raw trace digest>",
      "observations": [{"rows": 56, "route": "rccl"}]
    }
  ]
}
```

Batch candidate variant uses `"native-tp2"`; AWQ experiment is
`"awq-codepair"`, eligible rows 1–8, routes `"unpaired"` / `"paired"`,
and each rank also lists `eligible_layers` and `paired_layers` (actual
observed transform events, not deduplicated). If scheduler shape never enters
the targeted route, there is no comparable evidence: stop and diagnose.

```bash
python -m mi210_longctx.dispatch_gate control-diagnostic.json candidate-diagnostic.json
python -m mi210_longctx.replay_matrix a1.json a2.json b1.json b2.json
```

The first is a consistency check of normalized evidence, not an independent
trace parser, provenance verification, or hardware attestation. Raw trace
review remains mandatory; the second is output parity, not a dispatch
attestation. Advance to larger context/concurrency only after both pass and
unprofiled latency is separately measured. The independent single-card AWQ
microbenchmark remains valid in its narrower scope.
## Direct-launch raw CSV audit

For short rocprofv3 kernel/HIP CSV files, the following independent parser hashes
the same bytes it parses and verifies one exact direct hipLaunchKernel
correlation per selected dispatch, all on the specified trace agent and PID:

```bash
python -m mi210_longctx.rocprof_csv kernel_trace.csv hip_api_trace.csv \
  --pid <observed-pid> --agent "Agent 2" --symbol "<exact kernel symbol>"
```

Repeat the symbol option for each exact name. This is deliberately not a graph
replay parser or scheduler/request/rank identity attestation. A hipGraphLaunch
alone is rejected. Use the pinned standalone dispatch receipt for expected
hashes and symbols; that raw trace contains 23 selected dispatches with 23
unique direct launch correlations, split 8/8/7. The private raw CSV was audited
again with this parser; no new GPU run or performance claim is implied.

## Capture identity before correlation

CSV correlation IDs alone do not identify a capture: two files from unrelated
process lifetimes can reuse the same IDs even when the HIP PID matches. A
synthetic example joins correlation 10 from a HIP call at [80, 115] with a
kernel at [95, 130]; replacing the HIP file with another capture's call at
[1000, 1010] still passes an ID-only audit. These ranges illustrate the issue,
not observed GPU timestamps. The direct-launch helper is intentionally scoped
narrowly; its independent file digests do not establish common provenance.

For each new isolated diagnostic, create a unique empty output directory per
rank/capture, record the PID and process start ticks while it is alive, and
bind the actual physical device UUID, effective flags, build, workload and
request-phase markers to the captured artifacts. With rocprofv3 1.1.0, use the
supported `--output-config`, `--hip-trace`, `--kernel-trace` and `--marker-trace`
options when collecting the separate diagnostic trace; check the installed
help before launching. See the [ROCm 7.2.4 configuration output documentation](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-7.2.4/how-to/using-rocprofv3.html#configuration-output).
Retain the raw configuration, agent information, HIP, kernel and marker files
and hash all of them immediately after collection. The raw configuration can
contain environment variables and private paths: retain it privately and
publish only reviewed non-sensitive fields and artifact digests.

Check timestamp units and clock domains before comparing them. Within a verified
common clock, an asynchronous dispatch may start before the HIP call returns;
do not impose GPU-start >= host-return. If provenance, clock alignment, scheduler
row counts or request-phase attribution cannot be established, the integrated
route remains inconclusive. In particular, do not disable graph capture/replay
to obtain a passing trace and characterize it as graph-enabled serving evidence.
The earlier standalone direct-launch result remains a separate, narrower claim.
