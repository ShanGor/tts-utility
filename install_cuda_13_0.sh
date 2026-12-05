#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

echo "The CUDA 13.0.1 runfile cannot start on this Ubuntu 26.04 system because it requires libxml2.so.2."
echo "Installing the native Ubuntu 26.04 CUDA 13.4 toolkit instead. It matches PyTorch's CUDA 13 major version."

exec "$script_dir/install_cuda_13_4.sh" "$@"
