#!/usr/bin/env python3
"""Evaluate UniPose9D on PACE (Table 1).

Expected directory layout under --data-dir:
  <data-dir>/
    models/models_info.json
    test/
      000000/
        rgb/*.png
        depth/*.png
        mask_visib/*.png
        scene_camera.json
        scene_gt.json
        scene_gt_info.json
      ...
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from common import (
    DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    frame_to_label,
    load_pose_model,
    merge_rank_csvs,
    predict_instance_pose,
    rank_csv_path,
    resolve_checkpoint,
    resolve_config_path,
    resolve_device,
    should_process_index,
)
from metrics_pace import evaluate_pace_predictions

VISIB_THRESHOLD = 0.7


class PACETestDataset:
    """Official PACE test split reader (rigid objects with visib_fract > 0.7)."""

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.split_dir = self.data_dir / "test"
        models_info_path = self.data_dir / "models" / "models_info.json"
        if not models_info_path.is_file():
            models_info_path = self.data_dir / "models_eval" / "models_info.json"
        if not models_info_path.is_file():
            raise FileNotFoundError(f"Could not find models_info.json under {self.data_dir}/models/")
        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"PACE test directory not found: {self.split_dir}")

        models_info = json.loads(models_info_path.read_text())
        self.obj_id_to_cat: Dict[int, str] = {}
        for oid_str, info in models_info.items():
            ident = info.get("identifier", "")
            parts = ident.split("/")
            self.obj_id_to_cat[int(oid_str)] = parts[0] if len(parts) == 2 else "/".join(parts[:-1])

        self.scene_camera: Dict[str, dict] = {}
        self.scene_gt: Dict[str, dict] = {}
        self.scene_gt_info: Dict[str, dict] = {}
        self.samples: List[Tuple[str, str, int, str]] = []

        scenes = sorted(d for d in os.listdir(self.split_dir) if (self.split_dir / d).is_dir())
        for scene in scenes:
            sp = self.split_dir / scene
            mask_dir = sp / "mask_visib"
            if not mask_dir.is_dir():
                continue
            with (sp / "scene_camera.json").open("r") as f:
                self.scene_camera[scene] = json.load(f)
            with (sp / "scene_gt.json").open("r") as f:
                self.scene_gt[scene] = json.load(f)
            with (sp / "scene_gt_info.json").open("r") as f:
                self.scene_gt_info[scene] = json.load(f)

            gt_scene = self.scene_gt[scene]
            info_scene = self.scene_gt_info[scene]
            for mf in sorted(os.listdir(mask_dir)):
                if not mf.endswith(".png"):
                    continue
                frame_str, obj_str = mf[:-4].split("_")
                im_key = str(int(frame_str))
                obj_idx = int(obj_str)
                if info_scene[im_key][obj_idx]["visib_fract"] <= VISIB_THRESHOLD:
                    continue
                obj_id = int(gt_scene[im_key][obj_idx]["obj_id"])
                cat_name = self.obj_id_to_cat.get(obj_id, "")
                if "/" in cat_name:
                    continue
                self.samples.append((scene, frame_str, obj_idx, cat_name))

        print(f"[pace] Loaded {len(self.samples)} rigid test instances across {len(scenes)} scenes")

    def __len__(self) -> int:
        return len(self.samples)

    def load_sample(self, idx: int) -> Tuple[int, int, int, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        scene, frame_str, obj_idx, cat_name = self.samples[idx]
        sp = self.split_dir / scene
        im_key = str(int(frame_str))

        rgb_path = sp / "rgb" / f"{frame_str}.png"
        if not rgb_path.is_file():
            rgb_path = sp / "rgb" / f"{frame_str}.jpg"
        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if rgb is None:
            raise FileNotFoundError(f"Failed to read RGB image: {rgb_path}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        depth_path = sp / "depth" / f"{frame_str}.png"
        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            raise FileNotFoundError(f"Failed to read depth image: {depth_path}")
        depth = depth_raw.astype(np.float32) / 1000.0
        depth[depth < 0.001] = 0.0

        mask_path = sp / "mask_visib" / f"{frame_str}_{obj_idx:06d}.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Failed to read mask image: {mask_path}")

        K = np.asarray(self.scene_camera[scene][im_key]["cam_K"], dtype=np.float32).reshape(3, 3)
        return int(scene), int(frame_str), obj_idx, cat_name, rgb, depth, mask, K


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate UniPose9D on PACE.")
    ap.add_argument("--data-dir", required=True, help="Path to PACE dataset root.")
    ap.add_argument("--output-csv", required=True, help="Output CSV path (shard files get .rank{id}.csv).")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="Path to UniPose9D checkpoint.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to model config.yaml.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--total-processes", type=int, default=1)
    ap.add_argument("--process-id", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true", help="Merge shard CSVs (if present) and compute PACE AP.")
    ap.add_argument("--num-proc", type=int, default=10, help="Worker processes for PACE AP scoring.")
    args = ap.parse_args()

    if not args.eval_only:
        device = resolve_device(args.device)
        ckpt_path = resolve_checkpoint(args.checkpoint)
        cfg_path = resolve_config_path(ckpt_path, args.config)
        model, _ = load_pose_model(ckpt_path, cfg_path, device)

        ds = PACETestDataset(args.data_dir)
        out_csv = rank_csv_path(args.output_csv, args.process_id, args.total_processes)
        out_csv.parent.mkdir(parents=True, exist_ok=True)

        indices = [i for i in range(len(ds)) if should_process_index(i, args.process_id, args.total_processes)]
        with out_csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["scene_id", "im_id", "obj_idx", "R", "t", "s"])
            for i in tqdm(indices, desc=f"PACE[r{args.process_id}]", miniters=100):
                scene_id, im_id, obj_idx, cat_name, rgb, depth, mask, K = ds.load_sample(i)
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
                R, s = frame_to_label("pace", cat_name, R, s)
                writer.writerow([
                    scene_id,
                    im_id,
                    obj_idx,
                    " ".join(f"{v:.6f}" for v in R.reshape(-1)),
                    " ".join(f"{v:.6f}" for v in t.reshape(-1)),
                    " ".join(f"{v:.6f}" for v in s.reshape(-1)),
                ])

    if args.eval_only or args.total_processes <= 1:
        pred_path = merge_rank_csvs(args.output_csv) if args.eval_only else Path(args.output_csv)
        evaluate_pace_predictions(pred_path=str(pred_path), data_dir=args.data_dir, num_proc=args.num_proc)
    elif args.process_id == 0:
        print(
            f"[pace] Sharded run complete on rank 0. After all ranks finish, merge & score with:\n"
            f"  python eval/eval_pace.py --data-dir {args.data_dir} --output-csv {args.output_csv} --eval-only"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
