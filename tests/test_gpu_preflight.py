import unittest
from mi210_longctx.gpu_preflight import pid_counts, pid_devices, eligible_pairs


class TestPreflight(unittest.TestCase):
    def test_parse_process_mapping(self):
        counts = pid_counts({"system": {"PID1": "python, 1, 100, 0, 0", "PID2": "python, 0, 0, 0, 0",
                                               "PID3": "train, 2, 1000, 0, 1"}})
        self.assertEqual(pid_devices("PID 1 is using 1 DRM device(s):\n 0\nPID 2 is using 0 DRM device(s)\nPID 3 is using 2 DRM device(s):\n1 3", counts),
                         {1: [0], 2: [], 3: [1, 3]})

    def test_incomplete_or_inconsistent_mapping_fails_closed(self):
        for text in ("PID 2 is using 0 DRM device(s)", "PID 1 is using 1 DRM device(s):\n0", "PID 1 is using 2 DRM device(s):\n0 0\nPID 2 is using 0 DRM device(s)"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                pid_devices(text, {1: 2, 2: 0})

    def test_only_idle_nonreserved_xgmi_pairs(self):
        cards = {f"card{i}": {"Unique ID": f"0x{i + 1:016x}", "Card Series": "AMD Instinct MI210", "GFX Version": "gfx90a"}
                 for i in range(4)}
        memory = {k: {"VRAM Total Used Memory (B)": "0", "VRAM Total Memory (B)": str(64 * 1024**3)} for k in cards}
        topology = {"system": {}}
        for i in range(4):
            for j in range(i + 1, 4):
                topology["system"][f"(Topology) Link type between DRM devices {i} and {j}"] = "XGMI"
                topology["system"][f"(Topology) Hops between DRM devices {i} and {j}"] = "1"
        self.assertEqual(eligible_pairs(cards, memory, topology, {123: [1]}, {"GPU-0000000000000004"}),
                         [{"indices": [0, 2], "uuids": ["GPU-0000000000000001", "GPU-0000000000000003"]}])
        memory["card2"]["VRAM Total Used Memory (B)"] = str(2 * 1024**3)
        self.assertEqual(eligible_pairs(cards, memory, topology, {123: [1]}, {"GPU-0000000000000004"}), [])
        with self.assertRaises(ValueError):
            eligible_pairs(cards, memory, topology, {123: [99]})
