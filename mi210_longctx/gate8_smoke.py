"""Model-free fused AWQ gate/up projection check on one gfx90a GPU."""
import argparse
import ctypes
import json
from pathlib import Path

K, N, G, T = 5120, 8704, 128, 16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from .layout import pack

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one exclusive ROCm device")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a":
        raise RuntimeError("This smoke targets gfx90a")
    lib = ctypes.CDLL(str(args.library.resolve()))
    launch = lib.launch_gate_inline
    ptr, i32 = ctypes.c_void_p, ctypes.c_int
    launch.argtypes = [i32, *([ptr] * 5), i32, ptr]
    launch.restype = i32
    stream = torch.cuda.current_stream().cuda_stream

    # Uniform codes within each quantization group; distinct sides, groups and columns.
    groups = torch.arange(K // G)[:, None, None]
    sides = torch.arange(2)[None, :, None]
    columns = torch.arange(N)[None, None, :]
    codes = (groups + 3 * sides + columns) % 16
    zero = (3 * groups + sides + 5 * columns) % 16
    shift = (groups + sides + columns) % 3
    metadata = (((0x6400 + zero) << 16) | (0x2800 + shift * 0x0400)).to(torch.int32)
    effective = (codes-zero).float() * (2.0 ** (shift.float()-5))
    x = ((torch.arange(8*K) % 11 - 5) / 32).to(torch.float16).reshape(8,K)
    sums = x.float().reshape(8,K//G,G).sum(dim=2)
    projections = (sums @ effective.reshape(K//G,2*N)).to(torch.float16).float().reshape(8,2,N)
    gate, up = projections.unbind(dim=1)
    expected = (gate.double() * torch.sigmoid(gate.double()) * up.double()).to(torch.float16)

    # Each lane stores four 32-bit words; code is constant within its group.
    words = codes.reshape(K//G,2,N//T,T).permute(0,2,1,3)
    lane = torch.arange(64) % T
    words = (words[..., lane].unsqueeze(-1) * 0x11111111).to(torch.int32)
    words = words.expand(-1,-1,-1,-1,4).contiguous()
    tile_meta = metadata.reshape(K//G,2,N//T,T).permute(0,2,1,3).contiguous()
    striped = pack(x.cuda().contiguous(),32,8)
    weight_tile_major = words.permute(1,0,2,3,4).contiguous().cuda()
    weight_group_major = words.cuda()
    meta_group_column = metadata.contiguous().cuda()
    meta_group_tile = tile_meta.cuda()

    def ordered_half_bits(tensor):
        bits = tensor.view(torch.int16).to(torch.int32)
        return torch.where(bits < 0, -32768 - bits, bits)

    results = []
    baseline = None
    for variant in (0,1,2):
        weights = weight_group_major if variant == 1 else weight_tile_major
        meta = meta_group_tile if variant == 1 else meta_group_column
        output = torch.empty((8,N),dtype=torch.float16,device="cuda")
        result = launch(variant,striped.data_ptr(),weights.data_ptr(),meta.data_ptr(),None,output.data_ptr(),8,stream)
        if result != 0:
            raise RuntimeError(f"Gate variant {variant}: HIP launch error {result}")
        torch.cuda.synchronize()
        actual = output.cpu()
        if not torch.isfinite(actual).all():
            raise AssertionError(f"Gate variant {variant}: nonfinite output")
        max_ulp = int((ordered_half_bits(actual)-ordered_half_bits(expected)).abs().max())
        if max_ulp > 1:
            raise AssertionError(f"Gate variant {variant}: CPU reference differs by {max_ulp} FP16 ULP")
        if baseline is None:
            baseline = actual
        elif not torch.equal(baseline.view(torch.int16),actual.view(torch.int16)):
            raise AssertionError(f"Gate variant {variant}: layout changes FP16 bits")
        results.append({"variant":variant,"max_fp16_ulp_from_cpu":max_ulp,"exact_variant_parity":True})
    print(json.dumps({"scope":"synthetic gate/up operator only, no serving benchmark","K":K,"N":N,
                      "rows":8,"groups":K//G,"results":results},indent=2))


if __name__ == "__main__":
    main()
