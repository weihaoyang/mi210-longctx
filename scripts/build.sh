#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
build_dir="$root/build"
mkdir -p "$build_dir"
hipcc="${HIPCC:-hipcc}"
flags=(-O3 -fno-fast-math --offload-arch=gfx90a --shared -fPIC)
"$hipcc" "${flags[@]}" "$root/native/projection8.hip" -o "$build_dir/libprojection8.so" &
projection_pid=$!
"$hipcc" "${flags[@]}" -DAWQ_INPUT_GATHER=1 "$root/native/gate8.hip" -o "$build_dir/libgate8.so" &
gate_pid=$!
status=0
wait "$projection_pid" || status=$?
wait "$gate_pid" || status=$?
exit "$status"
