#!/usr/bin/env bash
# Build the i4r-moe feasibility benchmark for gfx1151.
set -e
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib:/opt/rocm/lib
HIPCC=${HIPCC:-/opt/rocm/bin/hipcc}
ARCH=${ARCH:-gfx1151}
mkdir -p build
echo "== hipcc: $($HIPCC --version | head -2 | tail -1)"
echo "== arch: $ARCH"

$HIPCC -O3 -fopenmp --offload-arch=$ARCH -o build/i4r_bench src/i4r_bench.hip \
  -Rpass-analysis=kernel-resource-usage 2> build/resource-usage.txt
echo "   build/i4r_bench            (pipeline benchmark + validation + real weights)"

$HIPCC -O2 --offload-arch=$ARCH -o build/wmma_probe src/wmma_probe.hip
$HIPCC -O3 --offload-arch=$ARCH -o build/peak_i4   src/peak.hip
$HIPCC -O3 --offload-arch=$ARCH -o build/peak_f16  src/peak_f16.hip
$HIPCC -O3 --offload-arch=$ARCH -o build/peak_chains src/peak_chains.hip
echo "   build/wmma_probe build/peak_i4 build/peak_f16 build/peak_chains"

# discover the IU4 fragment layout on this chip (writes wmma_layout.h)
./build/wmma_probe build/wmma_layout.h | tail -3
echo "== done"
