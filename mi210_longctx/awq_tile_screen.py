"""Screen exact zero AWQ tiles and 4-bit code entropy directly from a checkpoint."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from math import log2
from pathlib import Path
import struct

import numpy as np

TILES = ((16, 16), (32, 16), (128, 16))


@lru_cache(maxsize=16)
def header(path):
    with path.open("rb") as file:
        length, = struct.unpack("<Q", file.read(8))
        if length > 100_000_000:
            raise ValueError("Unexpected safetensors header size")
        return 8 + length, json.loads(file.read(length))


def mapped(path, name):
    base, entries = header(path)
    item = entries[name]
    if item["dtype"] != "I32":
        raise ValueError(f"Expected an int32 AWQ tensor: {name}")
    start, stop = item["data_offsets"]
    shape = item["shape"]
    if stop - start != 4 * int(np.prod(shape)):
        raise ValueError(f"Invalid AWQ tensor length: {name}")
    return np.memmap(path, dtype="<u4", mode="r", offset=base + start, shape=tuple(shape))


def scan(qweight, qzero, group_size):
    rows, words = qweight.shape
    if rows % group_size or qzero.shape != (rows // group_size, words) or words % 2:
        raise ValueError("Unexpected AWQ matrix/group geometry")
    q = qweight.reshape(rows // group_size, group_size, words)
    zero = q == qzero[:, None, :]
    zero_tiles = {}
    for k, n in TILES:
        if group_size % k:
            raise ValueError("Tile must fit wholly in one quantization group")
        cells = zero.reshape(rows // k, k, words // (n // 8), n // 8)
        total = rows // k * words // (n // 8)
        it = cells.all(axis=(1, 3)).sum()
        zero_tiles[f"{k}x{n}"] = [int(it), total]
    # Sample across quantization groups, every few lines and packed columns.
    # The output columns need not be permuted because each point and code use
    # exactly the same physical nibble as the corresponding quantization zero.
    p = q[::3,::17,::13]
    z = qzero[::3,None,::13]
    codes = np.zeros(16, dtype=np.int64)
    for offset in range(0,32,4):
        centered = ((p >> offset) - (z >> offset)) & 15
        codes += np.bincount(centered.ravel().astype(np.int64), minlength=16)
    return int(zero.sum()), zero.size, zero_tiles, codes


def report(root, groups_per_projection=None):
    config = json.loads((root / "config.json").read_text())
    group_size = config["quantization_config"]["group_size"]
    indices = sorted(root.glob("*.safetensors.index.json"))
    if len(indices) != 1:
        raise ValueError("Expected one safetensors index")
    mapping = json.loads(indices[0].read_text())["weight_map"]
    counts = defaultdict(lambda: [0,0,0,defaultdict(lambda:[0,0]),np.zeros(16,np.int64)])
    for name, shard in mapping.items():
        if not name.endswith(".qweight") or ".language_model.layers." not in name:
            continue
        family = name.split(".layers.",1)[1].split(".",1)[1].removesuffix(".qweight")
        zero_name = name.removesuffix("qweight") + "qzeros"
        w = mapped(root/shard,name)
        z = mapped(root/mapping[zero_name],zero_name)
        if groups_per_projection is not None:
            count = min(groups_per_projection, z.shape[0])
            start = (z.shape[0] - count) // 2
            w = w[start*group_size:(start+count)*group_size]
            z = z[start:start+count]
        empty, words, tiles, hist = scan(w,z,group_size)
        stats = counts[family]
        stats[0] += 1
        stats[1] += empty
        stats[2] += words
        for t,(num,den) in tiles.items():
            stats[3][t][0] += num
            stats[3][t][1] += den
        stats[4] += hist
    if not counts:
        raise ValueError("No packed language model projections found")
    out = {}
    for family,(modules,empty,words,tiles,hist) in sorted(counts.items()):
        sample = int(hist.sum())
        entropy = -sum(float(n)/sample*log2(float(n)/sample) for n in hist if n)
        out[family] = {
            "projections":modules,"packed_words":words,"zero_packed_words":empty,
            "tiles": {t:{"zero":num,"total":den} for t,(num,den) in tiles.items()},
            "sampled_codes":sample,"centered_code_entropy_bits":entropy,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--groups-per-projection", type=int, help="Read this many contiguous middle groups per projection")
    args = parser.parse_args()
    if args.groups_per_projection is not None and args.groups_per_projection < 1:
        parser.error("--groups-per-projection must be positive")
    print(json.dumps(report(args.checkpoint, args.groups_per_projection), indent=2))


if __name__ == "__main__":
    main()
