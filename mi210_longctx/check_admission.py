"""Read-only readiness check for the eight-slot MI210 release."""
import argparse
import json
from urllib.request import urlopen


def fetch(url, path):
    with urlopen(url.rstrip("/") + path, timeout=5) as response:
        return json.load(response)


def checks(info, slots, gateway):
    target = 262144
    reserve = 2 * max(
        info["speculative_num_steps"] * info["speculative_eagle_topk"],
        info["speculative_num_draft_tokens"],
    )
    admission = gateway["admission"]
    return {
        "backend_tp2": info.get("tp_size") == 2,
        "backend_fp8": info.get("kv_cache_dtype") == "fp8_e4m3",
        "backend_eagle_page1": info.get("speculative_algorithm") == "EAGLE" and info.get("page_size") == 1,
        "backend_eight_sequences": info.get("max_running_requests") == 8,
        "backend_context": info.get("context_length") == target,
        "backend_eight_full_windows": info.get("max_total_num_tokens", 0) >= 8 * (target + reserve),
        "bridge_eight_full_context_slots": (
            sorted((slot["id"], slot["n_ctx"]) for slot in slots) == [(i, target) for i in range(8)]
        ),
        "gateway_eight_slots": admission.get("slots") == 8,
        "gateway_eight_long_slots": admission.get("long_limit") == 8,
        "gateway_context": admission.get("context_window") == target,
        "gateway_ready": (gateway.get("status") == "ok" and admission.get("draining") is False),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field, port in (("backend", 19081), ("bridge", 8000), ("gateway", 8004)):
        parser.add_argument("--" + field, default=f"http://127.0.0.1:{port}")
    args = parser.parse_args()
    report = checks(fetch(args.backend, "/server_info"), fetch(args.bridge, "/slots"), fetch(args.gateway, "/health"))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if all(report.values()) else 1)


if __name__ == "__main__":
    main()
