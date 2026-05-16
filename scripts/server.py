"""
AGX Image Generation API Server
FastAPI server for FLUX.1-schnell and SDXL image generation.
Runs inside dustynv/l4t-pytorch:r36.4.0 container on Jetson AGX Orin.
"""

import io
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from diffusers import (
    FluxPipeline,
    StableDiffusionXLPipeline,
    DPMSolverMultistepScheduler,
)
import torch


# ─── Model Loading ───────────────────────────────────────────────

MODELS_DIR = "/workspace/models"

def load_flux() -> FluxPipeline:
    """Load FLUX.1-schnell pipeline (fp8 for memory efficiency)."""
    model_path = f"{MODELS_DIR}/flux1-schnell"
    pipe = FluxPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.float8_e4m3fn,
    ).to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()
    return pipe


def load_sdxl() -> StableDiffusionXLPipeline:
    """Load SDXL 1.0 pipeline."""
    model_path = f"{MODELS_DIR}/sdxl-1.0"
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
    ).to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()
    return pipe


# ─── Lifespan (lazy loading) ────────────────────────────────────

class AppState:
    flux: Optional[FluxPipeline] = None
    sdxl: Optional[StableDiffusionXLPipeline] = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lazy load models on first use."""
    print("AGX Image Generation API starting...")
    print("Models will load on first request (cold start ~30-60s)")
    yield


app = FastAPI(
    title="AGX Image Generation API",
    description="Industrial-grade image generation on NVIDIA Jetson AGX Orin",
    version="1.0.0",
    lifespan=lifespan,
)


# ─── Request/Response Models ────────────────────────────────────

class GenerateRequest(BaseModel):
    prompt: str = Field(..., description="Image description", min_length=1, max_length=1000)
    negative_prompt: Optional[str] = Field(None, description="What to avoid", max_length=1000)
    width: int = Field(1024, ge=256, le=2048, description="Image width")
    height: int = Field(1024, ge=256, le=2048, description="Image height")
    guidance_scale: float = Field(3.5, ge=1.0, le=20.0, description="CFG scale")
    num_steps: int = Field(4, ge=1, le=50, description="Number of diffusion steps")
    seed: Optional[int] = Field(None, description="Random seed for reproducibility")


class GenerateResponse(BaseModel):
    image_base64: str
    image_id: str
    model: str
    seed: int
    timing: dict


class ModelStatusResponse(BaseModel):
    gpu_memory_total_gb: float
    gpu_memory_available_gb: float
    flux_loaded: bool
    sdxl_loaded: bool
    pytorch_version: str
    cuda_version: str
    compute_capability: tuple


# ─── Endpoints ───────────────────────────────────────────────────

@app.get("/api/status", response_model=ModelStatusResponse)
async def status():
    """Check GPU and model status."""
    mem = torch.cuda.mem_get_info()
    total_gb = mem[1] / (1024**3)
    avail_gb = mem[0] / (1024**3)
    cc = torch.cuda.get_device_capability(0)
    return ModelStatusResponse(
        gpu_memory_total_gb=round(total_gb, 1),
        gpu_memory_available_gb=round(avail_gb, 1),
        flux_loaded=state.flux is not None,
        sdxl_loaded=state.sdxl is not None,
        pytorch_version=torch.__version__,
        cuda_version=str(torch.version.cuda),
        compute_capability=list(cc),
    )


@app.post("/api/generate-flux", response_model=GenerateResponse)
async def generate_flux(req: GenerateRequest):
    """Generate image using FLUX.1-schnell."""
    if state.flux is None:
        print("Loading FLUX model (cold start)...")
        state.flux = load_flux()
        print("FLUX model loaded.")

    seed = req.seed or np.random.randint(0, 2**32)
    image_id = str(uuid.uuid4())[:8]

    kwargs = dict(
        prompt=req.prompt,
        width=req.width,
        height=req.height,
        guidance_scale=req.guidance_scale,
        num_inference_steps=req.num_steps,
        generator=torch.Generator("cuda").manual_seed(seed),
        output_type="pil",
    )
    if req.negative_prompt:
        kwargs["negative_prompt"] = req.negative_prompt

    img = state.flux(**kwargs).images[0]

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return GenerateResponse(
        image_base64=buf.read().hex(),
        image_id=image_id,
        model="flux1-schnell",
        seed=seed,
        timing={"load": "lazy", "inference": "unknown"},
    )


@app.post("/api/generate-sdxl", response_model=GenerateResponse)
async def generate_sdxl(req: GenerateRequest):
    """Generate image using SDXL 1.0."""
    if state.sdxl is None:
        print("Loading SDXL model (cold start)...")
        state.sdxl = load_sdxl()
        print("SDXL model loaded.")

    seed = req.seed or np.random.randint(0, 2**32)
    image_id = str(uuid.uuid4())[:8]

    kwargs = dict(
        prompt=req.prompt,
        width=req.width,
        height=req.height,
        guidance_scale=req.guidance_scale,
        num_inference_steps=req.num_steps,
        generator=torch.Generator("cuda").manual_seed(seed),
        output_type="pil",
    )
    if req.negative_prompt:
        kwargs["negative_prompt"] = req.negative_prompt

    img = state.sdxl(**kwargs).images[0]

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return GenerateResponse(
        image_base64=buf.read().hex(),
        image_id=image_id,
        model="sdxl-1.0",
        seed=seed,
        timing={"load": "lazy", "inference": "unknown"},
    )


@app.get("/api/model/{model_name}/load", response_model=dict)
async def load_model(model_name: str):
    """Manually preload a model."""
    if model_name == "flux":
        state.flux = load_flux()
        return {"status": "loaded", "model": "flux1-schnell"}
    elif model_name == "sdxl":
        state.sdxl = load_sdxl()
        return {"status": "loaded", "model": "sdxl-1.0"}
    raise HTTPException(400, f"Unknown model: {model_name}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
