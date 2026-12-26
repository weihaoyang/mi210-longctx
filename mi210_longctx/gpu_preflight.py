"""Read-only ROCm preflight; an idle snapshot is not a GPU reservation."""

import argparse
from itertools import combinations
import json
import re
import subprocess
import time

CARD = re.compile(r"card([0-9]+)")
PID = re.compile(r"PID([0-9]+)")
MAPPING = re.compile(r"PID (\d+) is using (\d+) DRM device\(s\):?")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def pid_counts(payload):
    system = payload.get("system")
    if not isinstance(system, dict):
        raise ValueError("Missing ROCm PID inventory")
    result = {}
    for key, record in system.items():
        match = PID.fullmatch(key)
        if not match or not isinstance(record, str):
            raise ValueError("Unrecognized ROCm PID record")
        fields = record.rsplit(",", 4)
        if len(fields) != 5 or not fields[1].strip().isdigit():
            raise ValueError("Invalid ROCm device count")
        result[int(match[1])] = int(fields[1])
    return result


def pid_devices(text, counts):
    """Fail closed if a process/device relationship is missing or ambiguous."""
    lines = ANSI.sub("", text).splitlines()
    result = {}
    for i, line in enumerate(lines):
        match = MAPPING.fullmatch(line.strip())
        if not match:
            continue
        pid, count = map(int, match.groups())
        if pid in result or count != counts.get(pid):
            raise ValueError("PID mapping and PID inventory disagree")
        devices = []
        if count:
            if i + 1 >= len(lines):
                raise ValueError("Missing GPU list")
            tokens = lines[i + 1].split()
            if len(tokens) != count or any(not x.isdigit() for x in tokens):
                raise ValueError("Malformed GPU list")
            devices = [int(x) for x in tokens]
            if len(set(devices)) != count:
                raise ValueError("Duplicate GPU in PID mapping")
        result[pid] = devices
    if result.keys() != counts.keys():
        raise ValueError("Incomplete GPU mapping; retry after process churn")
    return result


def eligible_pairs(cards, memory, topology, processes, excluded=(), max_used_bytes=512 * 1024**2):
    candidates = {}
    occupied = {dev for devices in processes.values() for dev in devices}
    indexes = {int(m[1]) for k in cards if (m := CARD.fullmatch(k))}
    if occupied - indexes:
        raise ValueError("GPU mapping refers to unknown device")
    if not isinstance(memory, dict) or not isinstance(topology.get("system"), dict):
        raise ValueError("Missing memory or topology data")
    uuids = set()
    for key, card in cards.items():
        m = CARD.fullmatch(key)
        if not m:
            raise ValueError("Unrecognized card")
        index = int(m[1])
        unique = card["Unique ID"]
        if not isinstance(unique, str) or not re.fullmatch(r"0x[0-9a-fA-F]{16}", unique):
            raise ValueError("Invalid card UUID")
        uuid = "GPU-" + unique[2:].lower()
        if uuid in uuids:
            raise ValueError("Duplicate GPU UUID")
        uuids.add(uuid)
        used = int(memory[key]["VRAM Total Used Memory (B)"])
        total = int(memory[key]["VRAM Total Memory (B)"])
        if not 0 <= used <= total:
            raise ValueError("Invalid memory measurement")
        if (card.get("GFX Version") == "gfx90a" and
            card.get("Card Series") == "AMD Instinct MI210" and total >= 63 * 1024**3 and
            index not in occupied and uuid not in excluded and used <= max_used_bytes):
            candidates[index] = uuid
    links = topology["system"]
    result = []
    for i, j in combinations(sorted(candidates), 2):
        if (links.get(f"(Topology) Link type between DRM devices {i} and {j}") == "XGMI" and
            links.get(f"(Topology) Hops between DRM devices {i} and {j}") == "1"):
            result.append({"indices": [i, j], "uuids": [candidates[i], candidates[j]]})
    return result


def read_smi(executable, *flags, json_output=True):
    args = [executable, *flags]
    if json_output:
        args.append("--json")
    out = subprocess.run(args, capture_output=True, text=True, check=True, timeout=15).stdout
    return json.loads(out) if json_output else out


def snapshot(executable, excluded, max_used_bytes):
    before = pid_counts(read_smi(executable, "--showpids"))
    mappings = pid_devices(read_smi(executable, "--showpidgpus", json_output=False), before)
    ids = read_smi(executable, "--showbus", "--showuniqueid")
    product = read_smi(executable, "--showproductname")
    if ids.keys() != product.keys():
        raise ValueError("Card identities changed")
    cards = {k: dict(ids[k], **product[k]) for k in ids}
    memory = read_smi(executable, "--showmeminfo", "vram")
    topology = read_smi(executable, "--showtopotype", "--showtopohops")
    after = pid_counts(read_smi(executable, "--showpids"))
    if before != after:
        raise ValueError("PID inventory changed during snapshot")
    return eligible_pairs(cards, memory, topology, mappings, excluded, max_used_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rocm-smi", default="/opt/rocm/bin/rocm-smi")
    parser.add_argument("--exclude-uuid", action="append", default=[], help="Reserved or production devices")
    parser.add_argument("--max-idle-vram-mib", type=int, default=512)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--sample-delay", type=float, default=2)
    args = parser.parse_args()
    if args.samples < 2 or args.sample_delay < 0 or args.max_idle_vram_mib < 0:
        parser.error("Use at least two snapshots and nonnegative limits")
    results = []
    for n in range(args.samples):
        results.append(snapshot(args.rocm_smi, set(args.exclude_uuid), args.max_idle_vram_mib * 1024**2))
        if n < args.samples - 1:
            time.sleep(args.sample_delay)
    stable = [pair for pair in results[0] if all(pair in sample for sample in results[1:])]
    print(json.dumps({"stable_idle_pairs": stable, "samples": args.samples,
                      "reservation": False, "note": "Recheck immediately before an isolated launch."}, indent=2))
    return 0 if stable else 1


if __name__ == "__main__":
    raise SystemExit(main())
