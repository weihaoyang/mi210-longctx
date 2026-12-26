#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
out="${1:-$root/build/wide}"
mkdir -p -- "$out"
out="$(cd -- "$out" && pwd)"
source_dir="$root/integration/native/awq-wide"
if [[ "$out" == "$source_dir" ]]; then
    printf 'Use a separate build output directory.\n' >&2
    exit 2
fi
hipcc="${HIPCC:-hipcc}"
flags=(-O3 -fPIC -shared --offload-arch=gfx90a -ffp-contract=off)
files=(gate8_stream.hip projection8_stream.hip codepair.hip projection8_codepair.hip)
for file in "${files[@]}"; do cp -- "$source_dir/$file" "$out/$file"; done
cd "$out"
# AMD Clang's HIP fatbin and dynamic symbols vary with the output pathname.
# Build from local source copies and use only relative source/output spellings.
TMPDIR="$out" "$hipcc" "${flags[@]}" gate8_stream.hip -o libwide_awq_stream.so
TMPDIR="$out" "$hipcc" "${flags[@]}" codepair.hip -o libawq_codepair.so
sha256sum "${files[@]}" > sources.sha256
sha256sum libwide_awq_stream.so libawq_codepair.so > binaries.sha256
"$hipcc" --version > compiler.txt
printf 'Built two gfx90a native libraries, without launching a GPU workload: %s\n' "$out"
