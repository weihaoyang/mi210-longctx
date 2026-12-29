import copy
import json
import unittest
from unittest.mock import patch

from mi210_longctx.dialogue_speed import overlap_rates, overlap_token_counts, stream_requests
from mi210_longctx.verify_dialogue import check


def receipt(parallel, rate):
    count = 129
    first = 1
    fingerprint = {key: f"{i:064x}" for i, key in enumerate(("token_ids", "logprobs", "top5"), 1)}

    def phase(index):
        rows = [
            {
                "prompt_tokens": 255000 + i,
                "cached_tokens": 0 if index == 0 else 254990 + i,
                "completion_tokens": count,
                "first_frame_tokens": first,
                "token_frames": 65,
                "decode_seconds": (count - first) / rate,
                "decode_tokens_per_second": rate,
                "finish_reason": {"type": "length", "length": count},
                "output_sha256": fingerprint.copy(),
            }
            for i in range(parallel)
        ]
        if parallel == 1:
            return {"repetition": index, **rows[0]}
        return {"repetition": index, "requests": rows, "overlap_tokens": [96] * parallel,
                "overlap_seconds": 96 / rate, "overlap_decode_tokens_per_second": [rate] * parallel}

    inputs = [f"{i:064x}" for i in range(parallel)]
    data = {
        "input_sha256": inputs[0] if parallel == 1 else inputs,
        "max_new_tokens": count,
        "cold": phase(0),
        "replays": [phase(1)],
    }
    if parallel > 1:
        data.update(parallel=parallel, admission="one_batch")
    return data


class ReplayEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.current = receipt(1, 110), receipt(8, 45)
        self.reference = receipt(1, 67), receipt(8, 30)

    def test_meets_thresholds_and_matches_reference(self):
        report = check(*self.current, *self.reference)
        self.assertTrue(report["pass"])
        self.assertEqual(report["eight"]["cold"], [45] * 8)

    def test_one_slow_stream_fails_even_if_other_seven_are_fast(self):
        batch = self.current[1]["cold"]
        batch["overlap_tokens"][4] = 80
        batch["overlap_decode_tokens_per_second"][4] = 80 / batch["overlap_seconds"]
        self.assertFalse(check(*self.current, *self.reference)["pass"])

    def test_single_frame_preserves_parity_but_cannot_pass_speed_gate(self):
        row = self.current[0]["cold"]
        row.update(first_frame_tokens=row["completion_tokens"], token_frames=1,
                   decode_seconds=0, decode_tokens_per_second=None)
        report = check(*self.current, *self.reference)
        self.assertTrue(report["single"]["parity"])
        self.assertFalse(report["pass"])
        self.assertEqual(report["single"]["cold"], [])

    def test_a_missing_shared_window_fails(self):
        self.current[1]["replays"][0].update(
            overlap_tokens=[], overlap_seconds=0, overlap_decode_tokens_per_second=[]
        )
        self.assertFalse(check(*self.current, *self.reference)["pass"])

    def test_fingerprint_and_input_mismatches_fail(self):
        for kind in ("input", "fingerprint"):
            reference = copy.deepcopy(self.reference)
            if kind == "input":
                reference[0]["input_sha256"] = "f" * 64
            else:
                for row in (reference[0]["cold"], *reference[0]["replays"]):
                    row["output_sha256"]["top5"] = "f" * 64
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "differ"):
                check(*self.current, *reference)

    def test_mislabelled_warm_cache_fails(self):
        self.current[1]["replays"][0]["requests"][2]["cached_tokens"] = 0
        with self.assertRaisesRegex(ValueError, "Cache metadata"):
            check(*self.current, *self.reference)

    def test_overlap_counts_must_match_speeds(self):
        self.current[1]["cold"]["overlap_tokens"][3] += 1
        with self.assertRaisesRegex(ValueError, "Inconsistent overlap"):
            check(*self.current, *self.reference)

    def test_shared_interval_excludes_tokens_before_all_streams_start(self):
        frames = [[(0.0, 3), (0.4, 7), (0.9, 12)], [(0.4, 1), (0.7, 4), (1.0, 7)]]
        self.assertEqual(overlap_token_counts(frames), (0.5, [5, 3]))
        self.assertEqual(overlap_rates(frames), (0.5, [10.0, 6.0]))


class StreamCompletionTest(unittest.TestCase):
    def test_batch_done_does_not_hide_an_unfinished_or_aborted_request(self):
        class Response(list):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

        def message(index, count, reason=None):
            packet = {"index": index, "meta_info": {"prompt_tokens": 2, "completion_tokens": count,
                                                    "finish_reason": reason}}
            return b"data: " + json.dumps(packet).encode() + b"\n"

        for reason in (None, {"type": "abort"}, {"type": "length"}):
            packets = Response([message(0, 1), message(1, 1),
                                message(0, 2, {"type": "length"}), message(1, 2, reason), b"data: [DONE]\n"])
            with self.subTest(reason=reason), patch("mi210_longctx.dialogue_speed.urlopen", return_value=packets):
                if reason and reason["type"] == "length":
                    rows, _ = stream_requests("http://test.invalid", [[1, 2], [3, 4]], 2, 1)
                    self.assertEqual(len(rows), 2)
                else:
                    with self.assertRaisesRegex(ValueError, "completed normally"):
                        stream_requests("http://test.invalid", [[1, 2], [3, 4]], 2, 1)


if __name__ == "__main__":
    unittest.main()
