# Near-window decode budget and next experiment

This is an analysis of the checked-in historical [target-verification profiler
summary](../results/near-window-verify-budget.json), not a measurement of current
live requests. It is intended to turn the 100 token/s target into testable
engineering decisions. The archived trace covers one stream on TP2, not eight.

## Where time went

The two TP ranks are reported separately. Their median graph spans are
35.65-35.80 ms for the AWQ gate/tile trace, and 36.08-36.13 ms for the deep-window
draft diagnostic. Do not add the rank times: the ranks work concurrently.
Individual category medians are independent; their ratios to median span are
descriptive and not a partition of a single observed graph.

| Category | Approximate share of archived rank median | Candidate investigation |
| --- | ---: | --- |
| Attention PV | 33% | V-cache operand loading and split width; preserve ordered FP32 accumulation |
| AWQ projections | 30-32% | Code pairing, resident weights, memory instruction selection, operator timing |
| Attention QK | 14% | FP8 K decode and physical-slot scheduling, without changing score semantics |
| Everything else | remainder | GDN recurrence, communication, head projection, other kernels |

The archived exact fusion experiment is a useful negative control: merging QK
and PV was slower than the separate path. A more fused implementation is
not necessarily faster on this memory hierarchy.

## 100 token/s is a whole-iteration target

Let `e` be emitted tokens per complete verification/draft iteration (including
any target token emitted by the algorithm), not simply proposal count or an
ambiguous acceptance counter. Let `t` be elapsed end-to-end iteration time.
Throughput over a trace is `sum(e) / sum(t)`. It is not the mean of per-iteration
ratios. At 100 tokens/s, the allowed mean elapsed time is 10 ms per emitted token.

Using the 35.80 ms slower rank median from the AWQ gate/tile archive purely as
an illustrative verification-time budget:

| Mean emitted tokens per iteration | Entire iteration budget | Remaining after 35.80 ms verification |
| ---: | ---: | ---: |
| 2 | 20 ms | -15.80 ms |
| 3 | 30 ms | -5.80 ms |
| 4 | 40 ms | +4.20 ms |
| 5 | 50 ms | +14.20 ms |

Four emitted tokens leave little room for draft, CPU scheduling, synchronization
and streaming. Three do not fit under the illustrative verifier time alone.
The observed profiler graph span is **not** the measured critical path of a full
iteration; the table assumes no overlap with the remaining stages and cannot
establish a throughput bound for a different configuration.

Another illustrative sensitivity: halving the 10.86 ms AWQ category while
keeping every other graph bucket fixed would reduce 35.80 ms to about 30.37 ms,
approximately 1.18x verifier speed, not 2x end-to-end. It would still exceed the
30 ms three-token budget before draft or host work. This argues for measuring
the actual emitted-token distribution and targeting PV plus AWQ instead of
optimizing any one operator in isolation.

## Experiment order

1. Begin with the model-free code-pair fixture. First confirm nibble layout and
   exact FP16 outputs, then report projection latency separately from one-time
   packing cost. Do not subtract or amortize packing without recording the
   number of reuses of each resident weight buffer.
2. Run independent short A/A and B/B receipts for each declared process state,
   with an exactly matched A/B change. Resolve the first differing output
   field and actual scheduler grouping before interpreting gains.
3. Sweep context and concurrency. On each verified iteration capture emitted
   token count, verifier and draft spans, blocking host intervals, actual group
   shape and first/last token timing. Use device traces per rank, not the sum
   of the two rank durations.
4. Only then interpret near-window end-to-end single-stream and eight-stream
   numbers. The eight-stream 40 tokens/s per stream target needs its own
   shared-window measurements; the single-stream table cannot predict it.

No new GPU timing is claimed by this document.
