import copy
import json
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from mi210_longctx.dialogue_speed import digest, prefix_digests, stream_requests, overlap_token_counts, measure
from mi210_longctx.replay_compare import compare, first_divergence


def event(ids, total, reason=None, **extra):
    meta = {"prompt_tokens": 2, "cached_tokens": 0, "completion_tokens": total,
            "finish_reason": reason, "output_token_logprobs": [[-0.5, i, None] for i in ids],
            "output_top_logprobs": [[[-0.5, i, None]] for i in ids]}
    payload = {"output_ids": ids, "meta_info": meta, **extra}
    return b"data: " + json.dumps(payload).encode() + b"\n"


class FakeResponse(list):
    def __enter__(self):
        return iter(self)
    def __exit__(self, *args):
        return False


def replay(events, inputs=None, trace=True):
    if inputs is None:
        inputs = [[100, 101]]
    with patch("mi210_longctx.dialogue_speed.urlopen", return_value=FakeResponse(events)), \
         patch("mi210_longctx.dialogue_speed.perf_counter", side_effect=iter(range(100))):
        return stream_requests("http://127.0.0.1:30000", inputs, 3, 10,
                               verify_output=True, trace_output=trace)[0]


def receipt(row, variant):
    return {
        "manifest": {"base": {"engine_revision": "test-engine", "model_revision": "test-model",
                              "tokenizer_revision": "test-tokenizer", "hardware": "mock",
                              "rocm": "mock", "tp": 2, "kv_dtype": "fp8", "context_capacity": 32},
                     "variant": {"name": variant}},
        "input_sha256": digest([100, 101]), "max_new_tokens": 3,
        "cold": row, "replays": [copy.deepcopy(row)],
    }


class ReplayTests(unittest.TestCase):
    def test_cumulative_and_delta_agree(self):
        a = replay([event([3], 1), event([3, 4, 5], 3, {"type": "length"}), b"data: [DONE]\n"])[0]
        b = replay([event([3], 1), event([4, 5], 3, {"type": "length"}), b"data: [DONE]\n"])[0]
        self.assertEqual(a["output_sha256"], b["output_sha256"])
        self.assertEqual(a["output_trace_sha256"], b["output_trace_sha256"])
        self.assertEqual(a["output_sha256"]["token_ids"], digest([3, 4, 5]))
        result = compare(receipt(a, "control"), receipt(b, "candidate"))
        self.assertTrue(result["all_exact"])
        self.assertEqual(result["exact_pairs"], 2)

    def test_kv_empty_does_not_establish_process_state(self):
        row = replay([event([3], 1), event([4, 5], 3, {"type": "length"})])[0]
        a, b = receipt(row, "a"), receipt(copy.deepcopy(row), "b")
        with self.assertRaisesRegex(ValueError, "explicitly declared"):
            compare(a, b, require_known_process_state=True)
        a["process_state_at_first_request"] = "process-first"
        b["process_state_at_first_request"] = "warmed-process"
        with self.assertRaisesRegex(ValueError, "Unpaired process-state"):
            compare(a, b)
        b["process_state_at_first_request"] = "process-first"
        self.assertTrue(compare(a, b, require_known_process_state=True)["all_exact"])
        self.assertEqual(row["ttft_seconds"] + row["decode_seconds"], row["time_to_last_token_seconds"])
        self.assertTrue(row["request_started_at_utc"].endswith("+00:00"))

    def test_first_differing_id_even_with_equal_length(self):
        a = replay([event([3], 1), event([4, 5], 3, {"type": "length"})])[0]
        b = replay([event([3], 1), event([6, 5], 3, {"type": "length"})])[0]
        result = compare(receipt(a, "control"), receipt(b, "candidate"))
        self.assertFalse(result["all_exact"])
        self.assertEqual(result["results"][0]["first_divergence_1_based"]["token_ids"], 2)
        self.assertEqual(result["matched_pairs_by_field"]["token_ids"], 0)

    def test_logprob_only_difference(self):
        a = replay([event([3], 1), event([4, 5], 3, {"type": "length"})])[0]
        b = copy.deepcopy(a)
        changed = [[-0.5, 3, None], [-0.7, 4, None], [-0.5, 5, None]]
        b["output_sha256"]["logprobs"] = digest(changed)
        b["output_trace_sha256"]["logprobs"] = prefix_digests(changed)
        result = compare(receipt(a, "a"), receipt(b, "b"))
        self.assertTrue(result["results"][0]["matched_fields"]["token_ids"])
        self.assertEqual(result["results"][0]["first_divergence_1_based"]["logprobs"], 2)
        self.assertFalse(result["all_exact"])

    def test_single_frame_preserves_parity_and_end_to_end_latency(self):
        a = replay([event([3], 1), event([4, 5], 3, {"type": "length"})])[0]
        b = replay([event([3, 4, 5], 3, {"type": "length"}), b"data: [DONE]\n"])[0]
        self.assertEqual(b["token_frames"], 1)
        self.assertEqual(b["ttft_seconds"], b["time_to_last_token_seconds"])
        self.assertEqual(b["completion_tokens"], 3)
        self.assertIsNone(b["decode_tokens_per_second"])
        result = compare(receipt(a, "a"), receipt(b, "b"))
        self.assertTrue(result["all_exact"])
        self.assertEqual(result["performance_all_phases"]["pairs"], 2)
        self.assertEqual(result["performance_all_phases"]["comparable_decode_pairs"], 0)
        self.assertIsNone(result["performance_all_phases"]["median_decode_speedup"])
        self.assertIsNotNone(result["performance_all_phases"]["median_time_to_last_token_ratio"])

    def test_replay_median_keeps_denominator_and_all_rows(self):
        a = replay([event([3], 1), event([4, 5], 3, {"type": "length"})])[0]
        b = replay([event([3, 4, 5], 3, {"type": "length"})])[0]
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "input.json"
            archive.write_text(json.dumps({"input_ids": [100, 101]}))
            with patch("mi210_longctx.dialogue_speed.stream", side_effect=[a, b, a]):
                report = measure("http://test.invalid", "unused", archive, 3, 2, 1)
        self.assertEqual(len(report["replays"]), 2)
        self.assertEqual(report["replay_decode_rate_samples"], 1)
        self.assertEqual(report["replay_median_decode_tokens_per_second"], a["decode_tokens_per_second"])
        r = compare(receipt(a, "a"), {**receipt(b, "b"), "replays": [a]})
        self.assertEqual(r["performance_all_phases"]["pairs"], 2)
        self.assertEqual(r["performance_all_phases"]["comparable_decode_pairs"], 1)
        self.assertEqual(r["performance_all_phases"]["median_decode_speedup"], 1)

    def test_tied_frames_and_mixed_batch(self):
        packets = [event([3], 1, index=0), event([7, 8, 9], 3, {"type": "length"}, index=1),
                   event([4, 5], 3, {"type": "length"}, index=0), b"data: [DONE]\n"]
        with patch("mi210_longctx.dialogue_speed.urlopen", return_value=FakeResponse(packets)), \
             patch("mi210_longctx.dialogue_speed.perf_counter", side_effect=[0, 1, 1, 1, 2]):
            rows, frames = stream_requests("http://test.invalid", [[1, 2], [3, 4]], 3, 1, verify_output=True)
        self.assertEqual([r["token_frames"] for r in rows], [2, 1])
        self.assertEqual([r["decode_tokens_per_second"] for r in rows], [None, None])
        self.assertEqual(overlap_token_counts(frames), (0, []))

    def test_one_frame_without_terminal_fails(self):
        for reason in (None, {"type": "abort"}):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, "successful terminal"):
                replay([event([3, 4, 5], 3, reason), b"data: [DONE]\n"])

    def test_zero_token_completion_fails_frozen_replay_contract(self):
        with self.assertRaisesRegex(ValueError, "No output tokens"):
            replay([event([], 0, {"type": "stop"}), b"data: [DONE]\n"])

    def test_done_is_not_success(self):
        with self.assertRaisesRegex(ValueError, "successful terminal"):
            replay([event([3], 1), event([4, 5], 3), b"data: [DONE]\n"])

    def test_aborted_stream_is_not_success(self):
        with self.assertRaisesRegex(ValueError, "successful terminal"):
            replay([event([3], 1), event([4, 5], 3, {"type": "abort"})])

    def test_one_batch_done_cannot_mask_missing_slot_finish(self):
        with self.assertRaisesRegex(ValueError, "successful terminal"):
            replay([event([3], 1, index=0), event([7], 1, index=1),
                    event([4, 5], 3, {"type": "length"}, index=0),
                    event([8, 9], 3, index=1), b"data: [DONE]\n"],
                   inputs=[[100, 101], [102, 103]])

    def test_rewritten_prefix_rejected(self):
        with self.assertRaisesRegex(ValueError, "changed previously"):
            replay([event([3], 1), event([9, 4, 5], 3, {"type": "length"})])

    def test_reject_output_count_above_limit(self):
        with self.assertRaisesRegex(ValueError, "Invalid cumulative"):
            replay([event([3], 1), event([4, 5, 6], 4, {"type": "length"})])

    def test_no_trace_by_default(self):
        a = replay([event([3], 1), event([4, 5], 3, {"type": "length"})], trace=False)[0]
        self.assertIn("output_sha256", a)
        self.assertNotIn("output_trace_sha256", a)

    def test_manifest_workload_and_cache_must_match(self):
        row = replay([event([3], 1), event([4, 5], 3, {"type": "length"})])[0]
        a = receipt(row, "a")
        for key in ("model_revision", "rocm", "context_capacity"):
            with self.subTest(key=key):
                b = copy.deepcopy(a)
                b["manifest"]["base"][key] = "different"
                with self.assertRaisesRegex(ValueError, "Base manifests"):
                    compare(a, b)
        b = copy.deepcopy(a)
        b["input_sha256"] = digest([101, 100])
        with self.assertRaisesRegex(ValueError, "Unpaired workload"):
            compare(a, b)
        b = copy.deepcopy(a)
        b["cold"]["cached_tokens"] = 1
        with self.assertRaisesRegex(ValueError, "Unpaired cached_tokens"):
            compare(a, b)

    def test_missing_and_invalid_digest_not_exact(self):
        row = replay([event([3], 1), event([4, 5], 3, {"type": "length"})])[0]
        a = receipt(row, "a")
        a["cold"]["output_sha256"]["token_ids"] = None
        with self.assertRaisesRegex(ValueError, "Invalid output digests"):
            compare(a, a)

    def test_equal_output_hash_cannot_hide_contradictory_trace(self):
        row = replay([event([3], 1), event([4, 5], 3, {"type": "length"})])[0]
        a, b = receipt(row, "a"), receipt(copy.deepcopy(row), "b")
        b["cold"]["output_trace_sha256"]["token_ids"] = prefix_digests([3, 7, 5])
        with self.assertRaisesRegex(ValueError, "Output hash contradicts"):
            compare(a, b)

    def test_different_output_hash_cannot_hide_identical_trace(self):
        row = replay([event([3], 1), event([4, 5], 3, {"type": "length"})])[0]
        a, b = receipt(row, "a"), receipt(copy.deepcopy(row), "b")
        b["cold"]["output_sha256"]["token_ids"] = digest([3, 7, 5])
        with self.assertRaisesRegex(ValueError, "Output hash contradicts"):
            compare(a, b)

    def test_single_present_trace_must_be_valid(self):
        row = replay([event([3], 1), event([4, 5], 3, {"type": "length"})])[0]
        a, b = receipt(row, "a"), receipt(copy.deepcopy(row), "b")
        del b["cold"]["output_trace_sha256"]
        # The optional trace may be omitted, but a supplied one is validated.
        self.assertTrue(compare(a, b)["all_exact"])
        a["cold"]["output_trace_sha256"]["token_ids"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete prefix"):
            compare(a, b)

    def test_missing_extra_phase_rejected(self):
        row = replay([event([3], 1), event([4, 5], 3, {"type": "length"})])[0]
        a = receipt(row, "a")
        b = copy.deepcopy(a)
        b["replays"] = []
        with self.assertRaises(ValueError):
            compare(a, b)

    def test_divergence_at_early_stop(self):
        self.assertIsNone(first_divergence(["x"], ["x"]))
        self.assertEqual(first_divergence(["x", "y"], ["x"]), 2)


if __name__ == "__main__":
    unittest.main()
