# AGX Image Generation

Industrial-grade image generation on NVIDIA Jetson AGX Orin using FLUX.1-schnell and SDXL models, exposed via REST API.

## System

| Component | Value |
|---|---|
| Device | NVIDIA Jetson AGX Orin Developer Kit (64GB) |
| GPU | CC 8.7 (Ampere) |
| JetPack | 6.4.7 (R36.4) |
| CUDA | 12.6 |
| PyTorch | 2.4.0 (via `dustynv/l4t-pytorch:r36.4.0`) |

## Quick Start

### 1. Setup on AGX

```bash
# Run the setup script
ssh shino@10.0.4.69 'bash -s' < scripts/setup.sh
```

This verifies PyTorch CC 8.7 support and pulls the Docker image.

### 2. Download Models

```bash
# Download FLUX.1-schnell (fp8, ~4.4GB)
docker run --rm --runtime nvidia --gpus all -v $(pwd)/models:/workspace/models dustynv/l4t-pytorch:r36.4.0 \
  python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('black-forest-labs/FLUX.1-schnell', local_dir='/workspace/models/flux1-schnell')
"

# Download SDXL 1.0 (~6.7GB)
docker run --rm --runtime nvidia --gpus all -v $(pwd)/models:/workspace/models dustynv/l4t-pytorch:r36.4.0 \
  python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('stabilityai/stable-diffusion-xl-base-1.0', local_dir='/workspace/models/sdxl-1.0')
"
```

### 3. Start the API Server

```bash
# Option A: docker-compose
docker-compose up -d

# Option B: manual
ssh shino@10.0.4.69 'imgd-mount'
  pip install -r requirements.txt
  python server.py
  exit

# Option C: systemd (production)
```

### 4. Use the API

```bash
# Generate with FLUX
curl -X POST http://10.0.4.69:8080/api/generate-flux \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a beautiful sunset over mountains", "width": 1024, "height": 1024}'

# Generate with SDXL
curl -X POST http://10.0.4.69:8080/api/generate-sdxl \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a beautiful sunset over mountains", "width": 1024, "height": 1024}'

# Check status
curl http://10.0.4.69:8080/api/status
```

## Aliases (in ~/.bashrc)

| Alias | Command |
|---|---|
| `imgd` | Launch interactive container shell |
| `imgd-test` | Verify PyTorch/CUDA |
| `imgd-shell` | Same as imgd |
| `imgd-mount` | Mount current dir as /workspace |

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/api/status` | GPU and model status |
| POST | `/api/generate-flux` | Generate image with FLUX.1-schnell |
| POST | `/api/generate-sdxl` | Generate image with SDXL 1.0 |
| GET | `/api/model/{name}/load` | Manually preload a model |

## Architecture

```
[REST Client] ←→ [FastAPI :8080] ←→ [diffusers] ←→ [PyTorch CC 8.7] ←→ [FLUX.1 + SDXL]
                                    ↓
                              [TensorRT 10.4]
```

## Notes

- **PyTorch CC 8.7**: The container `dustynv/l4t-pytorch:r36.4.0` is essential — PyPI PyTorch does NOT support CC 8.7
- **Cold start**: First request after startup loads the model (~30-60s), subsequent requests are fast
- **Memory**: Models share 64GB RAM. FLUX needs ~10GB, SDXL needs ~6GB
- **Inference time**: ~2-5 min per image for FLUX, ~1-3 min for SDXL at 1024x1024

## File Structure

```
agx-image-gen/
  models/          # Downloaded model weights
  scripts/
    setup.sh       # One-time AGX setup
    server.py      # FastAPI image generation server
    requirements.txt
  docker-compose.yml
  docs/
    pytorch-cc87-fix.md
  README.md
```
