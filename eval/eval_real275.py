#!/usr/bin/env python3
"""Evaluate UniPose9D on NOCS REAL275 (Table 3).

Expected directory layout under --data-dir:
  <data-dir>/
    real_test/scene_*/0000_{color,depth}.png ...
    segmentation_results/REAL275/results_test_scene_*_*.pkl
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle

import cv2
import numpy as np
import torch
from tqdm import tqdm

from common import (
    DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    NOCS_CATEGORIES,
    fill_missing,
    frame_to_label,
    get_bbox_eval,
    load_depth_png,
    load_pose_model,
    predict_instance_pose,
    resolve_checkpoint,
    resolve_config_path,
    resolve_device,
    should_process_index,
)
from metrics_nocs import score_results_dir

INTRINSICS_REAL = np.array(
    [[591.0125, 0.0, 322.525], [0.0, 590.16775, 244.11084], [0.0, 0.0, 1.0]],
    dtype=np.float32,
)


class Real275TestDataset:
    """REAL275 test split with standard Mask R-CNN detections."""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        seg_dir = os.path.join(data_dir, "segmentation_results", "REAL275")
        pkls = sorted(glob.glob(os.path.join(seg_dir, "results_*.pkl")))
        if not pkls:
            raise FileNotFoundError(
                f"No REAL275 segmentation pickles found under {seg_dir}."
            )
        self.result_pkl_list = pkls
        print(f"[real275] Loaded {len(self.result_pkl_list)} test images from {seg_dir}")

    def __len__(self) -> int:
        return len(self.result_pkl_list)

    def __getitem__(self, index: int) -> dict:
        pkl_path = self.result_pkl_list[index]
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        rel_path = data["image_path"]
        if rel_path.startswith("data/"):
            rel_path = rel_path[5:]
        image_path = os.path.join(self.data_dir, rel_path)

        out = {
            k: data[k]
            for k in (
                "gt_class_ids",
                "gt_bboxes",
                "gt_RTs",
                "gt_scales",
                "gt_handle_visibility",
                "pred_class_ids",
                "pred_bboxes",
                "pred_scores",
                "pred_masks",
            )
        }
        rgb_bgr = cv2.imread(image_path + "_color.png")
        out["rgb"] = None if rgb_bgr is None else rgb_bgr[:, :, :3][:, :, ::-1].copy()
        depth = load_depth_png(image_path + "_depth.png")
        if depth is None:
            out["depth"] = None
            out["det_valid16"] = np.zeros(len(out["pred_class_ids"]), dtype=bool)
            return out

        depth = fill_missing(depth, 1000.0)
        valid = []
        for j in range(len(out["pred_class_ids"])):
            rmin, rmax, cmin, cmax = get_bbox_eval(out["pred_bboxes"][j], 480, 640)
            m = (out["pred_masks"][:, :, j] > 0) & (depth > 0)
            valid.append(int(m[rmin:rmax, cmin:cmax].sum()) > 16)
        out["det_valid16"] = np.array(valid, dtype=bool)
        out["depth"] = depth / 1000.0
        return out


@torch.no_grad()
def evaluate_image(data: dict, model, device: torch.device) -> dict:
    n_det = len(data["pred_class_ids"])
    kept, pred_RTs, pred_scales = [], [], []
    rgb, depth = data["rgb"], data["depth"]
    if rgb is None or depth is None:
        n_det = 0

    for j in range(n_det):
        if not data["det_valid16"][j]:
            continue
        pred = predict_instance_pose(
            rgb,
            depth,
            data["pred_masks"][:, :, j],
            INTRINSICS_REAL,
            model,
            device,
            num_tuples=10000,
            ransac_hops=3,
            scale_clustering=False,
        )
        if pred is None:
            continue

        R, t, s_tr = pred
        cls_id = int(data["pred_class_ids"][j])
        cat_name = NOCS_CATEGORIES[cls_id - 1] if 1 <= cls_id <= len(NOCS_CATEGORIES) else ""
        R_lab, s_lab = frame_to_label("nocs", cat_name, R, s_tr)

        s_norm = float(np.linalg.norm(s_lab))
        if s_norm <= 1e-8:
            s_norm = 1.0
        RT = np.eye(4, dtype=np.float32)
        RT[:3, :3] = R_lab * s_norm
        RT[:3, 3] = t
        pred_RTs.append(RT)
        pred_scales.append((s_lab / s_norm).astype(np.float32))
        kept.append(j)

    kept_arr = np.array(kept, dtype=np.int64)
    return {
        "gt_class_ids": data["gt_class_ids"],
        "gt_bboxes": data["gt_bboxes"],
        "gt_RTs": data["gt_RTs"],
        "gt_scales": data["gt_scales"],
        "gt_handle_visibility": data["gt_handle_visibility"],
        "pred_class_ids": np.asarray(data["pred_class_ids"])[kept_arr],
        "pred_bboxes": np.asarray(data["pred_bboxes"]).reshape(-1, 4)[kept_arr],
        "pred_scores": np.asarray(data["pred_scores"])[kept_arr],
        "pred_RTs": np.stack(pred_RTs) if pred_RTs else np.zeros((0, 4, 4), dtype=np.float32),
        "pred_scales": np.stack(pred_scales) if pred_scales else np.zeros((0, 3), dtype=np.float32),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate UniPose9D on NOCS REAL275.")
    ap.add_argument("--data-dir", default="", help="Path to NOCS dataset root.")
    ap.add_argument("--save-dir", required=True, help="Directory for per-image result .pkl files.")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="Path to UniPose9D checkpoint.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to model config.yaml.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--total-processes", type=int, default=1)
    ap.add_argument("--process-id", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true", help="Only score existing pickles in --save-dir.")
    args = ap.parse_args()

    if args.eval_only:
        score_results_dir(args.save_dir, dataset="real275")
        return 0

    if not args.data_dir:
        ap.error("--data-dir is required unless --eval-only is set.")

    device = resolve_device(args.device)
    ckpt_path = resolve_checkpoint(args.checkpoint)
    cfg_path = resolve_config_path(ckpt_path, args.config)
    model, _ = load_pose_model(ckpt_path, cfg_path, device)

    ds = Real275TestDataset(args.data_dir)
    os.makedirs(args.save_dir, exist_ok=True)
    indices = [i for i in range(len(ds)) if should_process_index(i, args.process_id, args.total_processes)]
    for i in tqdm(indices, desc=f"REAL275[r{args.process_id}]"):
        out_path = os.path.join(args.save_dir, os.path.basename(ds.result_pkl_list[i]))
        torch.manual_seed(i)
        np.random.seed(i)
        result = evaluate_image(ds[i], model, device)
        with open(out_path, "wb") as f:
            pickle.dump(result, f)

    if args.total_processes <= 1:
        score_results_dir(args.save_dir, dataset="real275")
    elif args.process_id == 0:
        print(
            f"[real275] Sharded run complete on rank 0. After all ranks finish, score with:\n"
            f"  python eval/eval_real275.py --save-dir {args.save_dir} --eval-only"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
