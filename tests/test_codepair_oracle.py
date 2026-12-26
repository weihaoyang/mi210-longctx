import unittest
from mi210_longctx.codepair_smoke import pair_reference, pair_bitops, consumer_codes, fixture_words, signed32


class CodepairOracleTests(unittest.TestCase):
    def test_all_nibble_positions_and_mixed_words(self):
        for word in fixture_words():
            paired = pair_reference(word)
            self.assertEqual(pair_bitops(word), paired)
            self.assertEqual(consumer_codes(word, False), tuple((word >> (4 * i)) & 15 for i in range(8)))
            self.assertEqual(consumer_codes(paired, True), consumer_codes(word, False))

    def test_negative_control_missing_permutation_is_detected(self):
        word = 0x76543210
        self.assertNotEqual(consumer_codes(word, True), consumer_codes(word, False))
        self.assertEqual(pair_reference(word), 0x75316420)

    def test_signed32_conversion(self):
        self.assertEqual(signed32(0xffffffff), -1)
        self.assertEqual(signed32(0x80000000), -(1 << 31))
        self.assertEqual(signed32(0x7fffffff), (1 << 31) - 1)
