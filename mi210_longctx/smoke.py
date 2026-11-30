"""Check wide AWQ projection with exact, generated test values."""
import ctypes
from pathlib import Path

import torch

from .layout import pack


def main():
    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError("A ROCm device is required")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a":
        raise RuntimeError("This build targets gfx90a")
    library = Path(__file__).resolve().parents[1] / "build" / "libprojection8.so"
    launch = ctypes.CDLL(str(library)).awq_striped_launch
    i32, pointer = ctypes.c_int, ctypes.c_void_p
    launch.argtypes = [i32] * 5 + [pointer] * 4 + [i32] * 3 + [pointer]
    launch.restype = i32

    k, n = 128, 32
    codes = torch.arange(n, device="cuda", dtype=torch.int32) % 14 + 1
    lane = torch.arange(64, device="cuda") % 16
    physical_codes = codes.view(2, 16)[:, lane]
    weights = (physical_codes[:, :, None] * 0x11111111).expand(-1, -1, 4).contiguous()
    metadata = torch.full((n,), 0x64003c00, device="cuda", dtype=torch.int32)
    stream = torch.cuda.current_stream().cuda_stream
    for rows in (6, 7):
        activations = ((torch.arange(rows * k, device="cuda") % 11 - 5) / 8)
        activations = activations.to(torch.float16).view(rows, k)
        expected = (activations.float().sum(dim=1, keepdim=True) * codes).to(torch.float16)
        for splits, instruction in ((1, 16), (2, 32)):
            striped = pack(activations, instruction, 8)
            output = torch.empty((8, n), device="cuda", dtype=torch.float16)
            status = launch(splits, 2, 0, 2, 2, striped.data_ptr(), weights.data_ptr(),
                            metadata.data_ptr(), output.data_ptr(), k, n, 8, stream)
            if status != 0:
                raise RuntimeError(f"AWQ launch returned HIP status {status}")
            assert torch.equal(output[:rows].view(torch.int16), expected.view(torch.int16))
            assert torch.count_nonzero(output[rows:]).item() == 0
            print(f"{rows} rows, {splits} split(s), exact FP16 output")


if __name__ == "__main__":
    main()
