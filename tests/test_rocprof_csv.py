import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mi210_longctx.rocprof_csv import audit_direct_launches


class RocprofCsvTest(unittest.TestCase):
    def audit(self, kernels=None, launches=None, symbols=("paired", "pack")):
        if kernels is None:
            kernels = [("KERNEL_DISPATCH", "Agent 2", 1, "paired", 10),
                       ("KERNEL_DISPATCH", "Agent 2", 2, "pack", 11)]
        if launches is None:
            launches = [("hipLaunchKernel", 42, 10), ("hipLaunchKernel", 42, 11)]
        with TemporaryDirectory() as tmp:
            kernel_path, hip_path = Path(tmp) / "kernel.csv", Path(tmp) / "hip.csv"
            with kernel_path.open("w", newline="") as f:
                csv.writer(f).writerows([("Kind", "Agent_Id", "Dispatch_Id", "Kernel_Name", "Correlation_Id"), *kernels])
            with hip_path.open("w", newline="") as f:
                csv.writer(f).writerows([("Function", "Process_Id", "Correlation_Id"), *launches])
            return audit_direct_launches(kernel_path, hip_path, pid=42, agent="Agent 2", symbols=symbols)

    def test_exact_correlated_symbols(self):
        result = self.audit()
        self.assertEqual(result["symbol_counts"], {"paired": 1, "pack": 1})
        self.assertEqual(result["target_hip_launch_correlations"], 2)
        self.assertEqual(len(result["kernel_trace_sha256"]), 64)

    def test_foreign_process_or_graph_launch_not_direct_evidence(self):
        for launch in [("hipLaunchKernel", 43, 10), ("hipGraphLaunch", 42, 10)]:
            with self.subTest(launch=launch), self.assertRaisesRegex(ValueError, "expected PID"):
                self.audit(launches=[launch, ("hipLaunchKernel", 42, 11)])

    def test_duplicate_correlation_or_dispatch_rejected(self):
        for dispatch, correlation in [(1, 11), (2, 10)]:
            with self.subTest(dispatch=dispatch, correlation=correlation), self.assertRaisesRegex(ValueError, "Duplicate"):
                self.audit(kernels=[("KERNEL_DISPATCH", "Agent 2", 1, "paired", 10),
                                    ("KERNEL_DISPATCH", "Agent 2", dispatch, "pack", correlation)])

    def test_wrong_agent_or_absent_exact_name_rejected(self):
        for agent, name in [("Agent 3", "paired"), ("Agent 2", "paired_suffix")]:
            with self.subTest(agent=agent, name=name), self.assertRaises(ValueError):
                self.audit(kernels=[("KERNEL_DISPATCH", agent, 1, name, 10),
                                    ("KERNEL_DISPATCH", "Agent 2", 2, "pack", 11)])
