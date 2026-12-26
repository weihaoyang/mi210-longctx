from datetime import datetime, timedelta, timezone
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mi210_longctx.dialogue_speed import digest, prefix_digests
from mi210_longctx.replay_matrix import replay_matrix


def receipt(variant, instance, tokens=(3, 4, 5), process="warmed-process"):
    fields = {"token_ids": list(tokens),
              "logprobs": [[-0.5, i, None] for i in tokens],
              "top5": [[[-0.5, i, None]] for i in tokens]}
    return {
        "manifest": {"base": {"engine_revision": "engine", "model_revision": "model",
                              "tokenizer_revision": "tokenizer", "hardware": "CPU fixture",
                              "rocm": "mock", "tp": 2, "kv_dtype": "fp8", "context_capacity": 32},
                     "variant": {"name": variant}},
        "process_state_at_first_request": process,
        "input_sha256": digest([1, 2]), "max_new_tokens": 3, "replays": [],
        "cold": {"prompt_tokens": 2, "cached_tokens": 0, "completion_tokens": 3,
                 "finish_reason": {"type": "length"}, "request_started_at_utc":
                     (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=instance)).isoformat(),
                 "first_frame_tokens": 1, "decode_tokens_per_second": 5.0,
                 "request_tokens_per_second": 3.0, "ttft_seconds": 0.6,
                 "output_sha256": {k: digest(v) for k, v in fields.items()},
                 "output_trace_sha256": {k: prefix_digests(v) for k, v in fields.items()}}
    }


class MatrixTest(unittest.TestCase):
    def test_passes_all_four_pairs(self):
        r = replay_matrix(receipt("a", 1), receipt("a", 2), receipt("b", 3), receipt("b", 4))
        self.assertEqual(r["acceptance"], "exact_serialized_outputs")
        self.assertTrue(r["all_exact"])
        self.assertEqual(len(r["pair_exact"]), 4)

    def test_cross_variant_matches_do_not_hide_self_repeat_failure(self):
        r = replay_matrix(receipt("a", 1), receipt("a", 2, (3, 7, 5)),
                          receipt("b", 3), receipt("b", 4, (3, 7, 5)))
        self.assertEqual(r["acceptance"], "self_repeat_failure")
        self.assertFalse(r["all_exact"])
        self.assertTrue(r["pair_exact"]["a_b_first"])
        self.assertTrue(r["pair_exact"]["a_b_repeat"])

    def test_reproducible_variants_can_disagree(self):
        r = replay_matrix(receipt("a", 1), receipt("a", 2),
                          receipt("b", 3, (3, 7, 5)), receipt("b", 4, (3, 7, 5)))
        self.assertEqual(r["acceptance"], "cross_variant_failure")
        self.assertFalse(r["all_exact"])

    def test_cli_rejects_false_cross_only_parity(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for variant, i, tokens in (("a", 1, (3, 4, 5)), ("a", 2, (3, 7, 5)),
                                       ("b", 3, (3, 4, 5)), ("b", 4, (3, 7, 5))):
                path = Path(temp) / f"{variant}{i}.json"
                path.write_text(json.dumps(receipt(variant, i, tokens)), encoding="utf-8")
                paths.append(str(path))
            result = subprocess.run([sys.executable, "-m", "mi210_longctx.replay_matrix", *paths],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(json.loads(result.stdout)["acceptance"], "self_repeat_failure")

    def test_reject_duplicate_or_cached_or_unknown_process(self):
        a1, a2, b1, b2 = (receipt("a", 1), receipt("a", 2), receipt("b", 3), receipt("b", 4))
        with self.assertRaisesRegex(ValueError, "Repeated request-start"):
            replay_matrix(a1, deepcopy(a1), b1, b2)
        a2["cold"]["cached_tokens"] = 1
        with self.assertRaisesRegex(ValueError, "zero cached"):
            replay_matrix(a1, a2, b1, b2)
        a2 = receipt("a", 2, process="process-first")
        with self.assertRaisesRegex(ValueError, "process-state"):
            replay_matrix(a1, a2, b1, b2)
