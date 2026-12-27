import copy
import unittest

from mi210_longctx.dispatch_gate import check_dispatch
from test_replay_matrix import receipt
from mi210_longctx.replay_matrix import replay_matrix


def evidence(variant, experiment="batch-verify"):
    candidate = variant == "candidate"
    flag = ("SGLANG_GFX90A_BATCH_VERIFY_TP2_AR" if experiment == "batch-verify"
            else "SGLANG_GFX90A_AWQ_INPLACE_CODES_LIB")
    value = ("1" if candidate else "0") if experiment == "batch-verify" else ("lib" if candidate else "")
    route = ("native-tp2" if candidate else "rccl") if experiment == "batch-verify" else ("paired" if candidate else "unpaired")
    ranks = []
    for i in range(2):
        ranks.append({"rank": i, "uuid": f"GPU-{i}", "pid": 10 + i + 2 * candidate,
                      "process_start_ticks": 100 + 2 * candidate,
                      "trace_sha256": str(i + 2 * candidate + 1) * 64,
                      "loaded_build_sha256": "a" * 64,
                      "observations": [{"rows": 56 if experiment == "batch-verify" else 8, "route": route}],
                      "eligible_layers": ["layer0", "layer1"],
                      "paired_layers": ["layer0", "layer1"] if candidate else []})
    return {"experiment": experiment, "variant": variant, "timed": False,
            "workload_sha256": "b" * 64, "effective_flags": {flag: value, "fixed": "1"},
            "ranks": ranks}


class DispatchGateTest(unittest.TestCase):
    def test_two_modes(self):
        for mode in ("batch-verify", "awq-codepair"):
            self.assertTrue(check_dispatch(evidence("control", mode),
                                           evidence("candidate", mode))["dispatch_evidence_consistent"])

    def test_equal_outputs_do_not_prove_dispatch(self):
        self.assertTrue(replay_matrix(receipt("a", 1), receipt("a", 2),
                                      receipt("b", 3), receipt("b", 4))["all_exact"])
        a, b = evidence("control"), evidence("candidate")
        for rank in b["ranks"]:
            rank["observations"][0]["route"] = "rccl"
        with self.assertRaisesRegex(ValueError, "Wrong observed dispatch"):
            check_dispatch(a, b)

    def test_both_ranks_required(self):
        a, b = evidence("control"), evidence("candidate")
        b["ranks"].pop()
        with self.assertRaisesRegex(ValueError, "both TP ranks"):
            check_dispatch(a, b)

    def test_shape_and_process_and_flags_are_matched(self):
        a, b = evidence("control"), evidence("candidate")
        for mutation in ("shape", "process", "flags", "trace"):
            bad = copy.deepcopy(b)
            if mutation == "shape":
                bad["ranks"][0]["observations"][0]["rows"] = 28
            elif mutation == "process":
                bad["ranks"][0]["pid"] = a["ranks"][0]["pid"]
                bad["ranks"][0]["process_start_ticks"] = a["ranks"][0]["process_start_ticks"]
            elif mutation == "flags":
                bad["effective_flags"]["fixed"] = "2"
            else:
                bad["ranks"][0]["trace_sha256"] = a["ranks"][0]["trace_sha256"]
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                check_dispatch(a, bad)

    def test_weight_pairing_is_once_per_fresh_layer(self):
        a, b = evidence("control", "awq-codepair"), evidence("candidate", "awq-codepair")
        b["ranks"][0]["paired_layers"].append("layer0")
        with self.assertRaisesRegex(ValueError, "exactly once"):
            check_dispatch(a, b)