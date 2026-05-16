# AGX Image Generation — Implementation Plan

## Goal
Industrial-grade image generation on NVIDIA Jetson AGX Orin using PyTorch CC 8.7, FLUX.1, and SDXL models, exposed via REST API.

## Success Criteria
1. PyTorch runs CUDA operations on AGX Orin CC 8.7 (matrix multiplication works)
2. FLUX.1-schnell model loads and generates images
3. SDXL 1.0 model loads and generates images
4. ComfyUI serves as UI + REST API
5. All models accessible via local API endpoints
6. Setup documented and version-controlled

## Architecture
```
[REST API] ←→ [ComfyUI API] ←→ [PyTorch CC 8.7] ←→ [FLUX.1 + SDXL Models]
                     ↓
                [TensorRT 10.4]
```

## Key Decision: Container-Based PyTorch
- PyTorch 2.12.0+cu126 from PyPI does NOT support CC 8.7 (kernels missing)
- nightly build also lacks CC 8.7 support
- Solution: `dustynv/l4t-pytorch:r36.4.0` Docker container with PyTorch 2.4.0 + CC 8.7
- Alternative: Build PyTorch from source with CC 8.7 (6+ hours, complex)

## Steps

### Phase 1: Foundation
1. Fix PyTorch via dustynv/l4t-pytorch container (DONE - verified working)
2. Install diffusers inside container
3. Document the fix in bashrc/env

### Phase 2: Model Download
4. Download FLUX.1-schnell fp8 GGUF (~4.4GB)
5. Download SDXL 1.0 (~6.7GB)

### Phase 3: Framework Setup
6. Install ComfyUI in container
7. Build FastAPI wrapper for image generation API
8. Test both models generate images correctly

### Phase 4: Production
9. Set up systemd service or docker-compose for persistence
10. Wire up Telegram notifications for job completion
11. Create GitHub repo with documentation
