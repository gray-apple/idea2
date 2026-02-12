import gc
import os
import argparse
import asyncio
from functools import partial
from io import BytesIO
from time import time
from typing import List, Tuple
from PIL import Image
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

# Debug output directory for saving Klein-edited images
DEBUG_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "debug_outputs")
os.makedirs(DEBUG_OUTPUT_DIR, exist_ok=True)

import torch
import uvicorn
from loguru import logger
from fastapi import FastAPI, UploadFile, File, APIRouter, Form
from fastapi.responses import Response, StreamingResponse
from starlette.datastructures import State

import o_voxel
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from config import settings
from modules.image_edit import KleinEditModule, ImageEditSelector, generate_seed_variants


def get_args() -> argparse.Namespace:
    """ Function for getting arguments """
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10006)
    return parser.parse_args()


def clean_vram() -> None:
    """ Function for cleaning VRAM. """
    gc.collect()
    torch.cuda.empty_cache()


executor = ThreadPoolExecutor(max_workers=1)


class MyFastAPI(FastAPI):
    state: State
    router: APIRouter
    version: str


@asynccontextmanager
async def lifespan(app: MyFastAPI) -> AsyncIterator[None]:
    logger.info("Loading Trellis 2 generator models ...")
    try:
        app.state.trellis_generator = Trellis2ImageTo3DPipeline.from_pretrained(settings.trellis_model_id)
        app.state.trellis_generator.to("cuda")

    except Exception as e:
        logger.exception(f"Exception during Trellis model loading: {e}")
        raise SystemExit("Trellis model failed to load → exiting server")

    # Initialize Klein Edit Module (required for image editing)
    try:
        logger.info("Loading FLUX.2-klein Edit model ...")
        app.state.klein_edit = KleinEditModule(settings)
        await app.state.klein_edit.startup()
    except Exception as e:
        logger.exception(f"Exception during FLUX.2-klein model loading: {e}")
        raise SystemExit("FLUX.2-klein model failed to load → exiting server")

    # Initialize Image Edit Selector (for multi-seed selection via vLLM)
    if settings.enable_multi_seed_selection:
        try:
            logger.info("Initializing Image Edit Selector (vLLM)...")
            app.state.image_edit_selector = ImageEditSelector(settings)
            logger.info("Image Edit Selector initialized.")
        except Exception as e:
            logger.warning(f"Failed to initialize Image Edit Selector: {e}")
            app.state.image_edit_selector = None
    else:
        app.state.image_edit_selector = None

    # Warmup with real image to pre-allocate GPU memory
    logger.info("Warming up pipeline...")
    try:
        warmup_image_path = os.path.join(os.path.dirname(__file__), "warmup_image.png")
        warmup_image = Image.open(warmup_image_path)
        # Pass loop=None during warmup to skip vLLM selection (avoid deadlock)
        # Warmup is just for GPU memory allocation, vLLM selection not needed
        _ = generation_block(warmup_image, seed=42, loop=None)
        clean_vram()
        logger.info("Warmup complete.")
    except Exception as e:
        logger.warning(f"Warmup failed (non-critical): {e}")
        clean_vram()

    yield

    # Cleanup
    if app.state.klein_edit is not None:
        await app.state.klein_edit.shutdown()


app = MyFastAPI(title="404 Base Miner Service", version="0.0.0")
app.router.lifespan_context = lifespan


def generate_edited_images_multi_seed(
    prompt_image: Image.Image,
    seed: int,
    edit_prompt: str,
    save_debug: bool = True
) -> Tuple[List[Image.Image], List[int]]:
    """Generate multiple Klein-edited images with different seeds."""
    seeds = generate_seed_variants(seed)
    edited_images = []

    logger.info(f"Generating {len(seeds)} Klein-edited images with seeds: {seeds}")
    for s in seeds:
        edited = app.state.klein_edit.edit_image(
            prompt_image=prompt_image,
            seed=s,
            prompt=edit_prompt
        )
        edited_images.append(edited)
        logger.debug(f"Generated edited image with seed {s}")

    # Save all edited images for debugging/reproducibility
    if save_debug:
        try:
            # Save original input image
            original_path = os.path.join(DEBUG_OUTPUT_DIR, f"original_seed{seed}.png")
            prompt_image.save(original_path)
            logger.info(f"Saved original image: {original_path}")

            # Save all Klein-edited images
            for i, (img, s) in enumerate(zip(edited_images, seeds)):
                debug_path = os.path.join(DEBUG_OUTPUT_DIR, f"klein_edited_seed{s}.png")
                img.save(debug_path)
                logger.info(f"Saved Klein-edited image {i+1}/{len(seeds)}: {debug_path}")
        except Exception as e:
            logger.warning(f"Failed to save debug images: {e}")

    return edited_images, seeds


async def select_best_edited_image_async(
    original_image: Image.Image,
    edited_images: List[Image.Image],
    seeds: List[int],
    base_seed: int
) -> Tuple[Image.Image, int]:
    """Async wrapper to select the best edited image using vLLM."""
    if app.state.image_edit_selector is None:
        # Fallback: return the middle image (original seed)
        middle_idx = len(edited_images) // 2
        return edited_images[middle_idx], seeds[middle_idx]

    best_image, best_seed, _ = await app.state.image_edit_selector.select_best_edit(
        original_image=original_image,
        edited_images=edited_images,
        seeds=seeds,
        base_seed=base_seed
    )
    return best_image, best_seed


def generation_block(prompt_image: Image.Image, seed: int = -1, loop: asyncio.AbstractEventLoop = None):
    """
    Function for 3D data generation using Klein-edited image.

    This uses FLUX.2-klein to edit the image with a specific prompt,
    optionally generating multiple versions with different seeds
    and using vLLM to select the best one before 3D reconstruction.
    """
    # Prompt for Klein image editing
    edit_prompt = "Show this object in three-quarters view and make sure it is fully visible, keep object colors exactly similar as original image. Turn background neutral solid color contrasting with an object. Keep all background objects, make it visible. Delete watermarks. Keep object colors. Sharpen image details"

    t_start = time()

    # Step 1: Edit image(s) using Klein
    if settings.enable_multi_seed_selection and app.state.image_edit_selector is not None:
        # Generate 3 edited images with seed-1, seed, seed+1
        logger.info("Multi-seed selection enabled: generating 3 Klein-edited images...")
        edited_images, seeds = generate_edited_images_multi_seed(prompt_image, seed, edit_prompt)

        t_klein = time()
        logger.debug(f"Klein multi-seed editing took: {(t_klein - t_start):.2f} secs.")

        # Step 1b: Use vLLM to select the best edited image
        logger.info("Selecting best edited image using vLLM...")
        if loop is not None:
            # Run async selection in the provided event loop
            future = asyncio.run_coroutine_threadsafe(
                select_best_edited_image_async(prompt_image, edited_images, seeds, seed),
                loop
            )
            edited_image, selected_seed = future.result(timeout=60)
        else:
            # Fallback: use middle image
            middle_idx = len(edited_images) // 2
            edited_image, selected_seed = edited_images[middle_idx], seeds[middle_idx]
            logger.warning("No event loop provided, using middle seed as fallback")

        t_select = time()
        logger.info(f"vLLM selection took: {(t_select - t_klein):.2f} secs. Selected seed: {selected_seed}")

        # Save the selected best image
        try:
            best_path = os.path.join(DEBUG_OUTPUT_DIR, f"selected_best_seed{selected_seed}.png")
            edited_image.save(best_path)
            logger.info(f"Saved selected best image: {best_path}")
        except Exception as e:
            logger.warning(f"Failed to save selected image: {e}")
    else:
        # Original single-seed behavior
        logger.info("Editing image with Klein (single seed)...")
        edited_image = app.state.klein_edit.edit_image(
            prompt_image=prompt_image,
            seed=seed,
            prompt=edit_prompt
        )

        t_klein = time()
        logger.debug(f"Klein image editing took: {(t_klein - t_start):.2f} secs.")

    # Step 2: Use Trellis2 single-image pipeline (1 view original)
    logger.info("Running Trellis2 single-image pipeline")
    mesh = app.state.trellis_generator.run(
        image=edited_image,
        seed=seed,
        pipeline_type="1024_cascade",
        sparse_structure_sampler_params={
            "steps": 12,
            "guidance_strength": 7.5,
        },
        shape_slat_sampler_params={
            "steps": 12,
            "guidance_strength": 3.0,
        },
        tex_slat_sampler_params={
            "steps": 12,
            "guidance_strength": 3.0,
        },
    )[0]
    mesh.simplify()

    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout=mesh.layout,
        voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=1000000,
        texture_size=1024,
        remesh=True,
        remesh_band=1,
        remesh_project=0,
        verbose=True
    )

    buffer = BytesIO()
    glb.export(buffer, extension_webp=False, file_type="glb")
    buffer.seek(0)

    t_get_model = time()
    logger.debug(f"Total Model Generation took: {(t_get_model - t_start)} secs.")

    # Cleanup at end of generation (same pattern as refactored-spoon)
    clean_vram()

    t_gc = time()
    logger.debug(f"Garbage Collection took: {(t_gc - t_get_model)} secs")

    return buffer


@app.post("/generate")
async def generate_model(prompt_image_file: UploadFile = File(...), seed: int = Form()) -> Response:
    """ Generates a 3D model as GLB file using Klein-edited single image """

    logger.info("Task received. Prompt-Image")

    contents = await prompt_image_file.read()
    prompt_image = Image.open(BytesIO(contents))

    loop = asyncio.get_running_loop()
    # Pass the event loop so async vLLM calls can be made from the executor thread
    # Use functools.partial to properly bind all arguments including loop
    func = partial(generation_block, prompt_image, seed, loop)
    buffer = await loop.run_in_executor(executor, func)
    buffer_size = len(buffer.getvalue())
    buffer.seek(0)
    logger.info(f"Task completed.")

    async def generate_chunks():
        chunk_size = 1024 * 1024  # 1 MB
        while chunk := buffer.read(chunk_size):
            yield chunk

    return StreamingResponse(
        generate_chunks(),
        media_type="application/octet-stream",
        headers={"Content-Length": str(buffer_size)}
    )


@app.get("/version", response_model=str)
async def version() -> str:
    """ Returns current endpoint version."""
    return app.version


@app.get("/health")
def health_check() -> dict[str, str]:
    """ Return if the server is alive """
    return {"status": "healthy"}


if __name__ == "__main__":
    args: argparse.Namespace = get_args()
    uvicorn.run(app, host=args.host, port=args.port, reload=False)
