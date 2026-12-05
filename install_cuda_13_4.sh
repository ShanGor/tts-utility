#!/usr/bin/env bash
set -Eeuo pipefail

if [[ "${EUID}" -ne 0 ]]; then
    echo "Run with sudo: sudo ./install_cuda_13_4.sh" >&2
    exit 1
fi

if [[ "$(dpkg --print-architecture)" != "amd64" ]]; then
    echo "This script is for Ubuntu 26.04 amd64." >&2
    exit 1
fi

if ! . /etc/os-release || [[ "${ID:-}" != "ubuntu" || "${VERSION_ID:-}" != "26.04" ]]; then
    echo "This script is for Ubuntu 26.04." >&2
    exit 1
fi

command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }

keyring_deb="$(mktemp /tmp/cuda-keyring.XXXXXX.deb)"
trap 'rm -f "$keyring_deb"' EXIT

curl --fail --location --retry 3 \
    https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/cuda-keyring_1.1-1_all.deb \
    --output "$keyring_deb"

dpkg -i "$keyring_deb"
apt-get update

# This toolkit-only package does not install the NVIDIA driver.
apt-get install -y cuda-toolkit-13-4

toolkit_dir=/usr/local/cuda-13.4
if [[ ! -x "$toolkit_dir/bin/nvcc" ]]; then
    echo "CUDA 13.4 was installed, but nvcc was not found at $toolkit_dir/bin/nvcc." >&2
    exit 1
fi

nvcc_output="$("$toolkit_dir/bin/nvcc" --version)"
printf '%s\n' "$nvcc_output"
if ! grep -q 'release 13\.4' <<< "$nvcc_output"; then
    echo "Expected CUDA 13.4 nvcc, but got a different version." >&2
    exit 1
fi

cat > /etc/profile.d/cuda-13.4.sh <<'EOF'
export CUDA_HOME=/usr/local/cuda-13.4
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
EOF
chmod 0644 /etc/profile.d/cuda-13.4.sh

echo "Installed. In your current shell, run:"
echo "source /etc/profile.d/cuda-13.4.sh"
echo "Then check: command -v nvcc && nvcc --version"
