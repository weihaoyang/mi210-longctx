import unittest
from mi210_longctx.synthetic_workload import generate


class SyntheticWorkloadTests(unittest.TestCase):
    def test_exact_lengths_distinct_and_deterministic(self):
        encode = lambda text: list(text.encode("utf-8"))
        a = generate(encode, 256, 8)
        b = generate(encode, 256, 8)
        self.assertEqual(a, b)
        self.assertEqual([len(x["input_ids"]) for x in a], [256] * 8)
        self.assertEqual(len({tuple(x["input_ids"]) for x in a}), 8)

    def test_undersized_prompt_fails(self):
        with self.assertRaises(ValueError):
            generate(lambda text: list(text.encode()), 1, 1)


if __name__ == "__main__":
    unittest.main()
