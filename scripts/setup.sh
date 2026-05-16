#!/bin/bash
# AGX Image Generation — Container Setup Script
# Run on AGX Orin via: ssh shino@10.0.4.69 'bash -s' < setup.sh
set -euo pipefail

echo "=== AGX Image Generation Setup ==="
echo "System: $(uname -m), JetPack: $(cat /etc/nv_tegra_release 2>/dev/null || echo 'unknown')"
echo "GPU: $(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null || echo 'unknown')"
echo "CUDA: $(nvcc --version 2>/dev/null | grep release | awk '{print $4}' || echo 'unknown')"

# Verify nvidia-container-runtime
echo ""
echo "Checking nvidia-container-runtime..."
docker info 2>/dev/null | grep -i "nvidia" || echo "WARNING: nvidia-container-runtime not found"

# Pull the image
echo ""
echo "Pulling dustynv/l4t-pytorch:r36.4.0..."
sudo docker pull dustynv/l4t-pytorch:r36.4.0

# Verify PyTorch
echo ""
echo "Verifying PyTorch CC 8.7 support..."
sudo docker run --rm --runtime nvidia --gpus all dustynv/l4t-pytorch:r36.4.0 \
  python3 -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA:', torch.cuda.get_device_name(0))
print('Compute Capability:', torch.cuda.get_device_capability(0))
print('CUDA Available:', torch.cuda.is_available())

# Matrix multiplication test
a = torch.randn(1000, 1000, device='cuda')
b = torch.randn(1000, 1000, device='cuda')
c = a @ b
print('Matrix mul OK:', c.shape)
print('PyTorch is WORKING on AGX Orin CC 8.7!')
"

echo ""
echo "=== Setup complete! ==="
echo "Use 'imgd' to enter the container shell."
echo "Use 'imgd-test' to verify PyTorch."
