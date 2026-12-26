<h1 align="center">UniPose9D</h1>

<p align="center"><strong>Universal Category Agnostic Object Pose Estimation</strong></p>

<p align="center">
  <a href="https://qq456cvb.github.io/">Yang You</a>
  &nbsp;&middot;&nbsp;
  <a href="https://scholar.google.com/citations?user=LhYjApUAAAAJ&amp;hl=en">Yi Du</a>
  &nbsp;&middot;&nbsp;
  <a href="https://www.linkedin.com/in/cole-harrison-ai/">Cole Harrison</a>
  &nbsp;&middot;&nbsp;
  <a href="https://geometry.stanford.edu/">Leonidas Guibas</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ICLR%202027-Accepted-1f6feb" alt="Accepted to ICLR 2027">
  <a href="https://arxiv.org/abs/2607.09985"><img src="https://img.shields.io/badge/arXiv-2607.09985-b31b1b" alt="arXiv 2607.09985"></a>
  <a href="https://arxiv.org/pdf/2607.09985"><img src="https://img.shields.io/badge/Paper-PDF-4c78a8" alt="Paper PDF"></a>
  <img src="https://img.shields.io/badge/Dataset-Coming%20Soon-2e7d32" alt="Dataset coming soon">
  <a href="https://huggingface.co/spaces/qq456cvb/UniPose9D">
    <img src="https://img.shields.io/badge/Demo-Hugging%20Face-ffd21e" alt="Hugging Face demo">
  </a>
</p>

> **News:** UniPose9D has been accepted to ICLR 2027.

UniPose9D is a category-agnostic foundation model for 9D object pose estimation.
Given an RGB-D observation (or an RGB image paired with predicted depth) and an
instance mask/ROI, it predicts rotation, translation, and metric size without
category labels, CAD models, mean-shape priors, or reference views.

<p align="center">
  <img src="images/teaser1.png" alt="UniPose9D pose estimates across real-world scenes" width="72%">
</p>

<p align="center">
  <img src="images/teaser2.png" alt="UniPose9D pose estimates across robotic, artistic, and animal scenes" width="85%">
</p>

This repository contains the inference-only release of `UniPose9D`. The main entrypoints are:

- `infer/app_unipose9d_pose.py`: single-object interactive UniPose9D pose estimation with SAM2 prompts.
- `infer/unipose9d_inference.py`: command-line UniPose9D pose inference from RGB plus a SAM2 point or text prompt.

## Setup

```bash
git lfs install
git lfs pull --include=checkpoints/last.ckpt
conda env create -f environment.yml
conda activate unipose9d
```

If you are cloning the repository from scratch, run the Git LFS command above before launching the app or CLI.

## Checkpoint

The UniPose9D checkpoint is stored in this GitHub repository with Git LFS at
`checkpoints/last.ckpt`. If `checkpoints/last.ckpt` is missing, or if it is a
small text pointer file, run:

```bash
git lfs pull --include=checkpoints/last.ckpt
```

To use a different local checkpoint, pass `--checkpoint /path/to.ckpt`.
Other large helper weights remain local cache files and are ignored under
`checkpoints/`.

Helper weights are also resolved through Hugging Face Hub when missing:

- SAM2 defaults to `facebook/sam2.1-hiera-large` and downloads `sam2.1_hiera_large.pt`.
- MoGe defaults to `Ruicheng/moge-2-vitl-normal`.
- GroundingDINO defaults to `IDEA-Research/grounding-dino-tiny`.

## Quick Start: CLI Pose Inference

Run the bundled example:

```bash
python infer/unipose9d_inference.py \
  --rgb examples/desktop_scene/example.jpg \
  --sam2-point 540 430 1
```

This uses `examples/desktop_scene`, generates an object mask from the point prompt, estimates depth and intrinsics with MoGe, estimates the object pose, and writes outputs to `outputs/example/`. You can also replace `--sam2-point` with `--sam2-text "object"` for text-prompted masking.

## Visual Examples

Single-object pose result from `examples/desktop_scene` using a SAM2 point prompt, MoGe-predicted depth/intrinsics, and the same inference defaults as the Gradio app:

<p>
  <img src="examples/readme_results/unipose9d_pose_result.png" alt="Desktop scene UniPose9D pose result" width="90%">
</p>

## Interactive Apps

Single-object UniPose9D pose app:

```bash
python infer/app_unipose9d_pose.py
```

## Use Your Own Image

Provide `--rgb` and exactly one SAM2 prompt source:

```bash
python infer/unipose9d_inference.py \
  --rgb /path/to/rgb.png \
  --sam2-text "object" \
  --output-dir /path/to/output
```

Optional inputs:

- `--sam2-point X Y LABEL` to generate a mask from point prompts. Repeat the flag as needed. Use `1` for foreground and `0` for background.
- `--sam2-text "object"` to generate a mask from a text prompt.
- `--depth /path/to/depth.npy` to provide depth directly. Depth must be metric (in metres); if it is in other units (e.g. millimetres from a sensor), convert it with `--depth-scale`.
- `--depth-scale FACTOR` multiplies raw `--depth` values by `FACTOR` to convert them to metres. Defaults to `1.0` (depth already in metres); use `0.001` for millimetre depth.
- `--intrinsics /path/to/intrinsics.npy` or `--fx --fy --cx --cy` to provide camera intrinsics.
- If `--depth` and/or `--intrinsics` are missing, the script estimates the missing pieces with MoGe.
- `--seed N` sets a random seed for reproducible pose estimates. Inference is otherwise non-deterministic and varies slightly between runs.

## Example Files

The bundled `examples/desktop_scene/example.jpg` is the RGB input for the single-object pose app and CLI.

## License

This project is released under the Apache License 2.0; see [LICENSE](LICENSE).

The vendored DINOv2 code under `third_party/dinov2/` is from Meta and is also
licensed under Apache 2.0; see `third_party/dinov2/LICENSE`.

## Acknowledgements

UniPose9D builds on several open-source projects:

- [DINOv2](https://github.com/facebookresearch/dinov2) (Meta) — visual features.
- [SAM2](https://github.com/facebookresearch/sam2) (Meta) — mask generation.
- [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) (IDEA Research) — text-prompted detection.
- [MoGe](https://github.com/microsoft/MoGe) (Microsoft) — depth and intrinsics estimation.

Each is distributed under its own license; please consult the respective
repositories before redistribution or commercial use.

## Citation

If you find UniPose9D useful in your research, please cite our paper:

```bibtex
@misc{you2026unipose9duniversalcategoryagnosticobject,
      title={UniPose9D: Universal Category-Agnostic Object Pose Estimation},
      author={Yang You and Yi Du and Cole Harrison and Leonidas Guibas},
      year={2026},
      eprint={2607.09985},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2607.09985},
}
```
