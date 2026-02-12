import io
import base64
import asyncio
import httpx
import json
import re
import time
from typing import Tuple, Optional, List
from PIL import Image
from pydantic import BaseModel
from openai import AsyncOpenAI

from config import Settings
from logger_config import logger


# --- OPTIMIZED PROMPTS (shorter but keep criteria) ---
SYSTEM_PROMPT = """You are a 3D preprocessing image evaluator. Respond with valid JSON only."""

USER_PROMPT_IMAGE_EDIT = """Compare edits for 3D reconstruction.

Criteria (lower penalty = better):
- Object Preservation: shape, details, colors intact?
- Background Cleanup: cleaner for 3D?
- Artifacts: distortions or hallucinations?
- Quality: sharper and clearer?

Penalty 0-10: 0=Perfect, 3=Minor, 5=Moderate, 7=Major, 10=Wrong

Output: {"penalty_1": <0-10>, "penalty_2": <0-10>, "issues": "<brief>"}"""


class JudgeResponse(BaseModel):
    penalty_1: int
    penalty_2: int
    issues: str


class ImageEditSelector:
    """
    Optimized selector with:
    1. Reduced max_tokens (32) for faster vLLM response
    2. Shorter prompts for faster processing
    3. Graceful truncation handling
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = AsyncOpenAI(
            base_url=settings.vllm_url,
            api_key=settings.vllm_api_key,
            http_client=httpx.AsyncClient(
                limits=httpx.Limits(max_keepalive_connections=10, max_connections=20)
            )
        )

    def _image_to_base64(self, image: Image.Image) -> str:
        """Convert PIL Image to base64 string."""
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode('utf-8').strip()

    def _bytes_to_base64(self, image_bytes: bytes) -> str:
        """Convert bytes to base64 string."""
        return base64.b64encode(image_bytes).decode('utf-8').strip()

    async def _call_vllm(
        self,
        original_b64: str,
        img1_b64: str,
        img2_b64: str,
        seed: int
    ) -> JudgeResponse:
        """Call vLLM to compare two edited images against the original."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Original:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{original_b64}"}},
                    {"type": "text", "text": "Edit 1:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img1_b64}"}},
                    {"type": "text", "text": "Edit 2:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img2_b64}"}},
                    {"type": "text", "text": USER_PROMPT_IMAGE_EDIT},
                ],
            },
        ]

        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "judge-response",
                "schema": JudgeResponse.model_json_schema(),
            },
        }

        try:
            start = time.time()
            completion = await self.client.chat.completions.create(
                model=self.settings.vllm_model_name,
                messages=messages,
                temperature=0.0,
                max_tokens=32,  # Optimized: reduced from 64
                response_format=response_format,
                seed=seed,
            )
            elapsed = time.time() - start
            logger.info(f"vLLM call time: {elapsed:.2f}s")

            choice = completion.choices[0]
            finish_reason = choice.finish_reason
            logger.debug(f"vLLM finish_reason: {finish_reason}")
            if finish_reason == "length":
                logger.warning("vLLM response truncated (max_tokens)")

            content = choice.message.content or ""
            content = content.strip()
            logger.debug(f"vLLM response: {content}")

            # Robust regex parsing (handles truncation gracefully)
            penalty_1_match = re.search(r'"penalty_1":\s*(\d+)', content)
            penalty_2_match = re.search(r'"penalty_2":\s*(\d+)', content)
            penalty_1 = int(penalty_1_match.group(1)) if penalty_1_match else 5
            penalty_2 = int(penalty_2_match.group(1)) if penalty_2_match else 5

            issues = ""
            if finish_reason != "length":
                try:
                    issues = json.loads(content).get('issues', '')
                except json.JSONDecodeError:
                    issues = "Incomplete JSON"

            return JudgeResponse(penalty_1=penalty_1, penalty_2=penalty_2, issues=issues)

        except Exception as e:
            logger.error(f"vLLM call failed: {e}")
            return JudgeResponse(penalty_1=5, penalty_2=5, issues="vLLM error")

    async def compare_two_images(
        self,
        original_image: Image.Image,
        edited_image1: Image.Image,
        edited_image2: Image.Image,
        seed: int
    ) -> Tuple[int, str]:
        """
        Compare two edited images against the original.
        Uses position-balanced duel (swap positions) to eliminate bias.
        """
        original_b64 = self._image_to_base64(original_image)
        img1_b64 = self._image_to_base64(edited_image1)
        img2_b64 = self._image_to_base64(edited_image2)

        # Position-balanced duel (parallel)
        logger.info("Running position-balanced comparison...")
        res_direct, res_swapped = await asyncio.gather(
            self._call_vllm(original_b64, img1_b64, img2_b64, seed),
            self._call_vllm(original_b64, img2_b64, img1_b64, seed)
        )

        # Calculate scores (average across swapped positions)
        score1 = (res_direct.penalty_1 + res_swapped.penalty_2) / 2
        score2 = (res_direct.penalty_2 + res_swapped.penalty_1) / 2

        logger.info(f"Image 1 score: {score1:.1f} (direct: {res_direct.penalty_1}, swapped: {res_swapped.penalty_2})")
        logger.info(f"Image 2 score: {score2:.1f} (direct: {res_direct.penalty_2}, swapped: {res_swapped.penalty_1})")

        issues = f"Direct: {res_direct.issues} | Swapped: {res_swapped.issues}"

        if score1 <= score2:
            return 0, issues  # Image 1 wins
        else:
            return 1, issues  # Image 2 wins

    async def select_best_edit(
        self,
        original_image: Image.Image,
        edited_images: List[Image.Image],
        seeds: List[int],
        base_seed: int
    ) -> Tuple[Image.Image, int, int]:
        """
        Select the best edited image from a list using tournament-style comparison.
        """
        if len(edited_images) == 0:
            raise ValueError("No edited images provided")

        if len(edited_images) == 1:
            return edited_images[0], seeds[0], 0

        logger.info(f"Selecting best from {len(edited_images)} edited images with seeds: {seeds}")
        start_time = time.time()

        # Tournament-style selection
        best_idx = 0
        for i in range(1, len(edited_images)):
            winner_idx, issues = await self.compare_two_images(
                original_image,
                edited_images[best_idx],
                edited_images[i],
                base_seed
            )
            if winner_idx == 1:
                logger.info(f"Seed {seeds[i]} beats seed {seeds[best_idx]}: {issues}")
                best_idx = i
            else:
                logger.info(f"Seed {seeds[best_idx]} beats seed {seeds[i]}: {issues}")

        selection_time = time.time() - start_time
        logger.success(f"Selected best edit (seed={seeds[best_idx]}, idx={best_idx}) in {selection_time:.2f}s")

        return edited_images[best_idx], seeds[best_idx], best_idx


def generate_seed_variants(seed: int) -> List[int]:
    """Generate seed variants: [seed-1, seed, seed+1] with proper handling for edge cases."""
    seeds = [max(0, seed - 1), seed, seed +2, seed + 3, seed + 4]
    seen = set()
    unique_seeds = []
    for s in seeds:
        if s not in seen:
            seen.add(s)
            unique_seeds.append(s)
    return unique_seeds
