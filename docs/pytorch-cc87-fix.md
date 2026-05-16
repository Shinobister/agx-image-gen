# PyTorch CC 8.7 Fix — Jetson AGX Orin

## Problem

PyTorch 2.12.0+cu126 from PyPI does NOT support CC 8.7 (AGX Orin 64GB GPU).
CUDA kernels missing — "no kernel image is available for execution on the device".

Even the nightly build (2.12.0.dev) lacks CC 8.7 support.

## Root Cause

PyTorch was compiled for compute capabilities 8.0 and 9.0, but AGX Orin 64GB uses
GPU architecture CC 8.7 (Ampere, Ada Lovelace). No kernel variants for CC 8.7 were
included in any PyPI release.

## Solution

Use `dustynv/l4t-pytorch:r36.4.0` Docker container:

| Component    | Version |
|-------------|---------|
| PyTorch     | 2.4.0 (with CC 8.7) |
| CUDA        | 12.6    |
| cuDNN       | 9.4     |
| TensorRT    | 10.4    |
| JetPack     | 36.4 (6.4.7) |

## Verification

```bash
# Quick CUDA test
docker run --rm --runtime nvidia --gpus all dustynv/l4t-pytorch:r36.4.0 \
  python3 -c "import torch; print('OK:', torch.randn(100,100,device='cuda').shape)"

# Diffusion operations test
docker run --rm --runtime nvidia --gpus all dustynv/l4t-pytorch:r36.4.0 \
  python3 -c "
import torch
from diffusers import DPMSolverMultistepScheduler
print('PyTorch:', torch.__version__)
print('CUDA:', torch.cuda.get_device_name(0))
print('CC:', torch.cuda.get_device_capability(0))
"
```

## Why Not Build From Source?

Building PyTorch from source with CC 8.7 takes 6+ hours on the AGX Orin and has
complex dependency resolution issues. The container is faster and more maintainable.

If host installation is required (no Docker):
```bash
pip install torch==2.4.0 \
  --index-url https://download.pytorch.org/whl/cu121 \
  -DCMAKE_CUDA_ARCHITECTURES=87
```

## Aliases (in ~/.bashrc)

| Alias       | Command |
|------------|---------|
| `imgd`     | Launch interactive container shell |
| `imgd-test`| Quick PyTorch/CUDA verification |
| `imgd-shell`| Same as imgd |
| `imgd-mount`| Mount current directory as /workspace |
