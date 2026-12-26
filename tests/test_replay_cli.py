"""Exercise the actual CLI through a localhost SSE endpoint (not a GPU test)."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
import unittest


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert payload["sampling_params"]["temperature"] == 0
        assert payload["return_logprob"] and payload["top_logprobs_num"] == 5
        ids = payload["input_ids"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        seq = [11, 13 if self.path.startswith("/changed/") else 12, 14]
        for n in (1, 3):
            packet = {"output_ids": seq[:n], "meta_info": {
                "prompt_tokens": len(ids), "cached_tokens": 0, "completion_tokens": n,
                "finish_reason": {"type": "length"} if n == 3 else None,
                "output_token_logprobs": [[-0.1, i, None] for i in seq[:n]],
                "output_top_logprobs": [[[-0.1, i, None]] for i in seq[:n]]}}
            self.wfile.write(("data: " + json.dumps(packet) + "\n\n").encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
    def log_message(self, *args):
        pass


class CliTest(unittest.TestCase):
    def test_real_http_and_exit_status(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                archive = folder / "archive.json"
                manifest = folder / "manifest.json"
                archive.write_text(json.dumps({"input_ids": [91, 92]}))
                base = {"engine_revision": "mock-engine", "model_revision": "mock-model",
                        "tokenizer_revision": "mock-tokenizer", "hardware": "mock CPU", "rocm": "mock",
                        "tp": 1, "kv_dtype": "mock", "context_capacity": 16}
                def run(variant):
                    manifest.write_text(json.dumps({"base": base, "variant": {"name": variant}}))
                    args = [sys.executable, "-m", "mi210_longctx.dialogue_speed",
                            "--base-url", f"http://127.0.0.1:{server.server_port}/{variant}",
                            "--model", "not-loaded", "--archive", str(archive),
                            "--max-new-tokens", "3", "--repeats", "0", "--process-state", "warmed-process",
                            "--require-cold-first", "--trace-output", "--manifest", str(manifest)]
                    result = subprocess.run(args, capture_output=True, check=True, text=True, timeout=15)
                    path = folder / (variant + ".json")
                    path.write_text(result.stdout)
                    return path
                baseline, same, changed = (run(v) for v in ("control", "same", "changed"))
                def check(candidate):
                    return subprocess.run([sys.executable, "-m", "mi210_longctx.replay_compare",
                                           str(baseline), str(candidate), "--require-exact", "--require-known-process-state"],
                                          capture_output=True, text=True, timeout=10)
                exact = check(same)
                self.assertEqual(exact.returncode, 0, exact.stderr)
                self.assertEqual(json.loads(exact.stdout)["exact_pairs"], 1)
                self.assertEqual(json.loads(baseline.read_text())["replays"], [])
                self.assertEqual(json.loads(baseline.read_text())["process_state_at_first_request"], "warmed-process")
                varied = check(changed)
                self.assertEqual(varied.returncode, 1, varied.stderr)
                report = json.loads(varied.stdout)
                self.assertEqual(report["results"][0]["first_divergence_1_based"]["token_ids"], 2)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
