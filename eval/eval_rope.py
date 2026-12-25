#!/usr/bin/env python3
"""Evaluate UniPose9D on Omni6DPose / ROPE (Table 2).

Expected directory layout under --data-dir:
  <data-dir>/
    ROPE/
      000000/
        000000_color.png
        000000_depth.exr
        000000_mask.exr
        000000_meta.json
      ...
"""
from __future__ import annotations

import os

# Must be set before importing cv2 so OpenCV can read .exr depth/mask files.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import argparse
import csv
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from common import (
    DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    load_pose_model,
    merge_rank_csvs,
    predict_instance_pose,
    rank_csv_path,
    resolve_checkpoint,
    resolve_config_path,
    resolve_device,
    should_process_index,
)
from metrics_rope import evaluate_rope_predictions

SAMPLE_FRAMES = 50


def load_rope_depth(path: str) -> np.ndarray:
    """Read ROPE EXR depth map in meters."""
    img = cv2.imread(path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if img is None:
        raise FileNotFoundError(
            f"Failed to read EXR depth {path}. Ensure OpenCV supports OpenEXR."
        )
    if img.ndim == 3:
        img = img[:, :, 0]
    return img.astype(np.float32)


def load_rope_mask(path: str) -> np.ndarray:
    """Read ROPE EXR instance mask as uint8 mask IDs."""
    img = cv2.imread(path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if img is None:
        raise FileNotFoundError(f"Failed to read EXR mask {path}")
    if img.ndim == 3:
        img = img[:, :, 2]
    return np.array(img * 255, dtype=np.uint8)


class ROPETestDataset:
    """Official Omni6DPose ROPE real test split reader (50 evenly spaced frames/scene)."""

    def __init__(self, data_dir: str):
        base = Path(data_dir)
        self.rope_dir = base / "ROPE" if (base / "ROPE").is_dir() else base
        if not self.rope_dir.is_dir():
            raise FileNotFoundError(f"ROPE directory not found under {data_dir}")

        self.samples: List[Tuple[int, int, str, Path]] = []
        scenes = sorted(d for d in os.listdir(self.rope_dir) if (self.rope_dir / d).is_dir())
        for scene in scenes:
            sp = self.rope_dir / scene
            meta_files = sorted(f for f in os.listdir(sp) if "_meta.json" in f)
            if len(meta_files) >= SAMPLE_FRAMES:
                interval = len(meta_files) / float(SAMPLE_FRAMES)
                indices = sorted(int(round(interval * i)) for i in range(SAMPLE_FRAMES))
                meta_files = [meta_files[idx] for idx in indices]
            scene_id = int(scene)
            for mf in meta_files:
                mp = sp / mf
                im_id = int(mf.split("_")[0])
                with mp.open("r") as f:
                    meta = json.load(f)
                for obj_key in meta.get("objects", {}):
                    self.samples.append((scene_id, im_id, obj_key, mp))

        print(f"[rope] Loaded {len(self.samples)} test instances across {len(scenes)} scenes")

    def __len__(self) -> int:
        return len(self.samples)

    def load_sample(self, idx: int) -> Tuple[int, int, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        scene_id, im_id, obj_key, meta_path = self.samples[idx]
        with meta_path.open("r") as f:
            meta = json.load(f)

        rgb_path = str(meta_path).replace("_meta.json", "_color.png")
        depth_path = str(meta_path).replace("_meta.json", "_depth.exr")
        mask_path = str(meta_path).replace("_meta.json", "_mask.exr")

        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        if rgb is None:
            raise FileNotFoundError(f"Failed to read RGB image: {rgb_path}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        depth = load_rope_depth(depth_path)
        mask_all = load_rope_mask(mask_path)
        mask_id = int(meta["objects"][obj_key]["id"])
        mask = (mask_all == mask_id).astype(np.uint8) * 255

        ci = meta["camera"]["intrinsics"]
        K = np.array(
            [[ci["fx"], 0.0, ci["cx"]], [0.0, ci["fy"], ci["cy"]], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        K[0, :] *= w / float(ci["width"])
        K[1, :] *= h / float(ci["height"])
        return scene_id, im_id, obj_key, rgb, depth, mask, K


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate UniPose9D on Omni6DPose / ROPE.")
    ap.add_argument("--data-dir", required=True, help="Path to Omni6DPose root (or ROPE dir).")
    ap.add_argument("--output-csv", required=True, help="Output CSV path (shard files get .rank{id}.csv).")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="Path to UniPose9D checkpoint.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to model config.yaml.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--total-processes", type=int, default=1)
    ap.add_argument("--process-id", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true", help="Merge shard CSVs (if present) and compute ROPE AUC/VUS.")
    ap.add_argument("--workers", type=int, default=10, help="Worker processes for ROPE AUC/VUS scoring.")
    args = ap.parse_args()

    if not args.eval_only:
        device = resolve_device(args.device)
        ckpt_path = resolve_checkpoint(args.checkpoint)
        cfg_path = resolve_config_path(ckpt_path, args.config)
        model, _ = load_pose_model(ckpt_path, cfg_path, device)

        ds = ROPETestDataset(args.data_dir)
        out_csv = rank_csv_path(args.output_csv, args.process_id, args.total_processes)
        out_csv.parent.mkdir(parents=True, exist_ok=True)

        indices = [i for i in range(len(ds)) if should_process_index(i, args.process_id, args.total_processes)]
        with out_csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["scene_id", "im_id", "obj_idx", "R", "t", "s"])
            for i in tqdm(indices, desc=f"ROPE[r{args.process_id}]", miniters=100):
                scene_id, im_id, obj_key, rgb, depth, mask, K = ds.load_sample(i)
                pred = predict_instance_pose(
                    rgb,
                    depth,
                    mask,
                    K,
                    model,
                    device,
                    num_tuples=10000,
                    ransac_hops=2,
                    scale_clustering=True,
                )
                if pred is None:
                    continue
                R, t, s = pred
                writer.writerow([
                    scene_id,
                    im_id,
                    obj_key,
                    " ".join(f"{v:.6f}" for v in R.reshape(-1)),
                    " ".join(f"{v:.6f}" for v in t.reshape(-1)),
                    " ".join(f"{v:.6f}" for v in s.reshape(-1)),
                ])

    if args.eval_only or args.total_processes <= 1:
        pred_path = merge_rank_csvs(args.output_csv) if args.eval_only else Path(args.output_csv)
        evaluate_rope_predictions(pred_csv=str(pred_path), data_dir=args.data_dir, num_workers=args.workers)
    elif args.process_id == 0:
        print(
            f"[rope] Sharded run complete on rank 0. After all ranks finish, merge & score with:\n"
            f"  python eval/eval_rope.py --data-dir {args.data_dir} --output-csv {args.output_csv} --eval-only"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
