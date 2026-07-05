from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
HF_CACHE_DIR = ROOT / ".cache" / "huggingface"
DEFAULT_SAM2_MODEL_ID = "facebook/sam2.1-hiera-large"
DEFAULT_GROUNDING_MODEL = "IDEA-Research/grounding-dino-tiny"


@dataclass(frozen=True)
class Sam2ModelSpec:
    model_id: str
    checkpoint_filename: str
    config_name: str


SAM2_MODEL_SPECS = {
    spec.model_id: spec
    for spec in [
        Sam2ModelSpec("facebook/sam2.1-hiera-tiny", "sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"),
        Sam2ModelSpec("facebook/sam2.1-hiera-small", "sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"),
        Sam2ModelSpec(
            "facebook/sam2.1-hiera-base-plus",
            "sam2.1_hiera_base_plus.pt",
            "configs/sam2.1/sam2.1_hiera_b+.yaml",
        ),
        Sam2ModelSpec("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"),
    ]
}


def get_sam2_model_spec(model_id: str) -> Sam2ModelSpec:
    try:
        return SAM2_MODEL_SPECS[model_id]
    except KeyError as exc:
        supported = ", ".join(sorted(SAM2_MODEL_SPECS))
        raise ValueError(f"Unsupported SAM2 model id {model_id!r}. Supported values: {supported}.") from exc


def resolve_sam2_config(model_id: str) -> str:
    return get_sam2_model_spec(model_id).config_name


def resolve_sam2_checkpoint(model_id: str) -> tuple[Path, bool]:
    from huggingface_hub import hf_hub_download

    spec = get_sam2_model_spec(model_id)
    checkpoint_path = ROOT / "checkpoints" / spec.checkpoint_filename
    if checkpoint_path.exists():
        return checkpoint_path, False

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_path = Path(
        hf_hub_download(
            repo_id=model_id,
            repo_type="model",
            filename=spec.checkpoint_filename,
            local_dir=str(checkpoint_path.parent),
            cache_dir=str(HF_CACHE_DIR),
        )
    )
    if not downloaded_path.exists():
        raise RuntimeError(f"Failed to download SAM2 checkpoint for {model_id!r} to {downloaded_path}.")
    if downloaded_path.resolve() != checkpoint_path.resolve():
        raise RuntimeError(
            f"Downloaded SAM2 checkpoint to {downloaded_path}, but expected it at {checkpoint_path}."
        )
    return checkpoint_path, True


def normalize_grounding_text_prompt(text_prompt: str) -> str:
    prompt = text_prompt.strip().lower()
    if not prompt:
        raise ValueError("GroundingDINO text prompt must not be empty.")
    if not prompt.endswith("."):
        prompt += "."
    return prompt


def build_sam2_predictor(sam2_checkpoint: Path, sam2_config: str, device: torch.device):
    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "SAM2 mask generation requires the `sam2` package. Install the updated inference environment first."
        ) from exc

    if not sam2_checkpoint.exists():
        raise FileNotFoundError(f"SAM2 checkpoint does not exist: {sam2_checkpoint}")

    sam2_model = build_sam2(sam2_config, str(sam2_checkpoint), device=str(device))
    return SAM2ImagePredictor(sam2_model)


def build_grounding_dino(grounding_model_name: str, device: torch.device):
    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Text-prompt mask generation requires `transformers` and its GroundingDINO dependencies."
        ) from exc

    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    grounding_processor = AutoProcessor.from_pretrained(grounding_model_name, cache_dir=str(HF_CACHE_DIR))
    grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(
        grounding_model_name,
        cache_dir=str(HF_CACHE_DIR),
    ).to(device)
    grounding_model.eval()
    return grounding_processor, grounding_model


@torch.inference_mode()
def predict_mask_from_points(
    predictor,
    image_rgb: np.ndarray,
    point_coords: np.ndarray,
    point_labels: np.ndarray,
) -> tuple[np.ndarray, dict]:
    predictor.set_image(image_rgb)
    masks, scores, _ = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        box=None,
        multimask_output=True,
    )

    if masks.ndim == 4:
        masks = masks.squeeze(1)
    if masks.ndim == 2:
        masks = masks[None, ...]

    best_idx = int(np.argmax(scores))
    return masks[best_idx].astype(bool), {
        "source": "sam2_points",
        "sam2_score": float(np.asarray(scores).reshape(-1)[best_idx]),
    }


@torch.inference_mode()
def predict_mask_from_text(
    grounding_processor,
    grounding_model,
    predictor,
    image_rgb: np.ndarray,
    text_prompt: str,
    device: torch.device,
    box_threshold: float,
    text_threshold: float,
) -> tuple[np.ndarray, dict]:
    from PIL import Image

    normalized_text_prompt = normalize_grounding_text_prompt(text_prompt)
    pil_image = Image.fromarray(image_rgb)
    inputs = grounding_processor(images=pil_image, text=normalized_text_prompt, return_tensors="pt").to(device)
    outputs = grounding_model(**inputs)
    results = grounding_processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[pil_image.size[::-1]],
    )

    if len(results) == 0 or len(results[0]["boxes"]) == 0:
        raise ValueError(f"GroundingDINO returned no detections for text prompt {text_prompt!r}.")

    boxes = results[0]["boxes"].detach().float().cpu()
    scores = results[0]["scores"].detach().float().cpu()
    labels = list(results[0]["labels"])
    best_idx = int(torch.argmax(scores).item())
    box = boxes[best_idx : best_idx + 1].numpy()

    predictor.set_image(image_rgb)
    masks, mask_scores, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=box,
        multimask_output=False,
    )

    if masks.ndim == 4:
        masks = masks.squeeze(1)
    if masks.ndim == 2:
        masks = masks[None, ...]

    return masks[0].astype(bool), {
        "source": "sam2_text",
        "input_text_prompt": text_prompt,
        "text_prompt": normalized_text_prompt,
        "grounding_model": grounding_model.name_or_path,
        "selected_label": labels[best_idx],
        "selected_box_xyxy": box[0].tolist(),
        "selected_grounding_score": float(scores[best_idx].item()),
        "num_grounding_detections": int(len(boxes)),
        "sam2_score": float(np.asarray(mask_scores).reshape(-1)[0]),
    }
