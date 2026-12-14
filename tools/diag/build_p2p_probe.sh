#!/usr/bin/env bash
# Build the P2P probe: verifies whether GPU0 kernels can actually read GPU1
# memory (cudaDeviceCanAccessPeer can report OK while the IOMMU blocks it).
set -euo pipefail
NVCC="${NVCC:-$(command -v nvcc || ls -d /usr/local/cuda*/bin/nvcc | head -1)}"
ARCH="${ARCH:-sm_120}"
"$NVCC" -O2 -arch="$ARCH" "$(dirname "$0")/p2p_probe.cu" -o /tmp/p2p_probe
echo "built /tmp/p2p_probe (arch $ARCH)"
"$NVCC" -O2 -arch="$ARCH" "$(dirname "$0")/p2p_bar.cu" -o /tmp/p2p_bar
echo "built /tmp/p2p_bar (large peer allocation / BAR1 window test)"
