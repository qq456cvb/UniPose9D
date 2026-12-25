#!/usr/bin/env python3
"""Evaluate UniPose9D on HouseCat6D (Table 4).

Expected directory layout under --data-dir:
  <data-dir>/
    test_scene1/
      intrinsics.txt
      rgb/*.png
      depth/*.png
      instance/*.png
      labels/*_label.pkl
    test_scene2/ ...
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
from typing import Optional

import cv2
import numpy as np
import torch
from tqdm import tqdm

from common import (
    DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    HOUSECAT6D_CATEGORIES,
    fill_missing,
    frame_to_label,
    load_depth_png,
    load_pose_model,
    predict_instance_pose,
    resolve_checkpoint,
    resolve_config_path,
    resolve_device,
    should_process_index,
)
from metrics_nocs import score_results_dir


class HouseCat6DTestDataset:
    """HouseCat6D test scenes with GT instance masks and completed depth."""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        scenes_rgb = sorted(glob.glob(os.path.join(data_dir, "test_scene*", "rgb")))
        imgs = [p for s in scenes_rgb for p in sorted(glob.glob(os.path.join(s, "*.png")))]
        if not imgs:
            raise FileNotFoundError(
                f"No HouseCat6D test images found under {data_dir}/test_scene*/rgb/*.png."
            )
        self.test_img_list = imgs
        print(f"[housecat6d] Loaded {len(self.test_img_list)} test images from {data_dir}")

    def __len__(self) -> int:
        return len(self.test_img_list)

    def __getitem__(self, index: int) -> dict:
        img_path = self.test_img_list[index]
        with open(img_path.replace("rgb", "labels").replace(".png", "_label.pkl"), "rb") as f:
            gts = pickle.load(f)

        mask_img = cv2.imread(img_path.replace("rgb", "instance"))
        if mask_img is None:
            raise FileNotFoundError(f"Missing instance mask for {img_path}")
        mask_target = mask_img[:, :, 2].astype(np.float32)

        rgb = cv2.imread(img_path)[:, :, :3][:, :, ::-1].copy()
        intrinsics = np.loadtxt(os.path.join(img_path.split("rgb")[0], "intrinsics.txt")).reshape(3, 3)
        depth = fill_missing(load_depth_png(img_path.replace("rgb", "depth")), 1000.0)

        num_instance = len(gts["class_ids"])
        flag_instance = np.zeros(num_instance, dtype=bool)
        masks = []
        for j in range(num_instance):
            inst_mask = (mask_target == gts["instance_ids"][j]) & (depth > 0)
            masks.append(inst_mask)
            if int(np.sum(inst_mask)) > 16:
                flag_instance[j] = True

        s = np.linalg.norm(gts["gt_scales"], axis=1)
        gt_RTs = []
        for j in range(len(gts["rotations"])):
            mat = np.eye(4, dtype=np.float32)
            mat[:3, :3] = gts["rotations"][j] * s[j]
            mat[:3, 3] = gts["translations"][j]
            gt_RTs.append(mat)
        gt_RTs = np.stack(gt_RTs, axis=0) if gt_RTs else np.zeros((0, 4, 4), dtype=np.float32)

        ret = {
            "gt_class_ids": np.array(gts["class_ids"]),
            "gt_bboxes": np.array(gts["bboxes"]),
            "gt_RTs": gt_RTs,
            "gt_scales": np.array(gts["gt_scales"]) / s[:, np.newaxis],
            "scene_name": os.path.basename(os.path.dirname(os.path.dirname(img_path))),
            "img_index": int(os.path.splitext(os.path.basename(img_path))[0]),
        }
        if np.any(flag_instance):
            ret["rgb"] = rgb
            ret["depth"] = depth / 1000.0
            ret["intrinsics"] = intrinsics.astype(np.float32)
            ret["pred_class_ids"] = np.array(gts["class_ids"])[flag_instance]
            ret["pred_bboxes"] = np.array(gts["bboxes"])[flag_instance]
            ret["pred_scores"] = np.ones(int(flag_instance.sum()), dtype=np.float32)
            ret["pred_masks"] = np.stack(masks, axis=-1)[:, :, flag_instance]
        return ret


@torch.no_grad()
def evaluate_image(data: dict, model, device: torch.device) -> Optional[dict]:
    if "rgb" not in data:
        return None
    rgb, depth, intrinsics = data["rgb"], data["depth"], data["intrinsics"]
    instance_masks = data["pred_masks"]

    kept, pred_RTs, pred_scales = [], [], []
    for i in range(instance_masks.shape[-1]):
        pred = predict_instance_pose(
            rgb,
            depth,
            instance_masks[:, :, i],
            intrinsics,
            model,
            device,
            num_tuples=3000,
            ransac_hops=2,
            scale_clustering=False,
            bbox_max_window=440,
        )
        if pred is None:
            continue

        R, t, s_tr = pred
        cls_id = int(data["pred_class_ids"][i])
        cat_name = HOUSECAT6D_CATEGORIES[cls_id - 1] if 1 <= cls_id <= len(HOUSECAT6D_CATEGORIES) else ""
        R_lab, s_lab = frame_to_label("housecat6d", cat_name, R, s_tr)

        s_norm = float(np.linalg.norm(s_lab))
        if s_norm <= 1e-8:
            s_norm = 1.0
        RT = np.eye(4, dtype=np.float32)
        RT[:3, :3] = R_lab * s_norm
        RT[:3, 3] = t
        pred_RTs.append(RT)
        pred_scales.append((s_lab / s_norm).astype(np.float32))
        kept.append(i)

    if not pred_RTs:
        return None

    kept_arr = np.array(kept, dtype=np.int64)
    return {
        "gt_class_ids": data["gt_class_ids"],
        "gt_bboxes": data["gt_bboxes"],
        "gt_RTs": data["gt_RTs"],
        "gt_scales": data["gt_scales"],
        "pred_class_ids": data["pred_class_ids"][kept_arr],
        "pred_bboxes": data["pred_bboxes"][kept_arr],
        "pred_scores": data["pred_scores"][kept_arr],
        "pred_RTs": np.stack(pred_RTs, axis=0),
        "pred_scales": np.stack(pred_scales, axis=0),
        "scene_name": data["scene_name"],
        "img_index": data["img_index"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate UniPose9D on HouseCat6D.")
    ap.add_argument("--data-dir", default="", help="Path to HouseCat6D root containing test_scene*.")
    ap.add_argument("--save-dir", required=True, help="Directory for per-image result .pkl files.")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="Path to UniPose9D checkpoint.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to model config.yaml.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--total-processes", type=int, default=1)
    ap.add_argument("--process-id", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true", help="Only score existing pickles in --save-dir.")
    args = ap.parse_args()

    if args.eval_only:
        score_results_dir(args.save_dir, dataset="housecat6d")
        return 0

    if not args.data_dir:
        ap.error("--data-dir is required unless --eval-only is set.")

    device = resolve_device(args.device)
    ckpt_path = resolve_checkpoint(args.checkpoint)
    cfg_path = resolve_config_path(ckpt_path, args.config)
    model, _ = load_pose_model(ckpt_path, cfg_path, device)

    ds = HouseCat6DTestDataset(args.data_dir)
    os.makedirs(args.save_dir, exist_ok=True)
    indices = [i for i in range(len(ds)) if should_process_index(i, args.process_id, args.total_processes)]
    for i in tqdm(indices, desc=f"HouseCat6D[r{args.process_id}]"):
        data = ds[i]
        res = evaluate_image(data, model, device)
        if res is None:
            continue
        scene_dir = os.path.join(args.save_dir, data["scene_name"])
        os.makedirs(scene_dir, exist_ok=True)
        out_path = os.path.join(scene_dir, f"results_test_{data['scene_name']}_{data['img_index']:04d}.pkl")
        with open(out_path, "wb") as f:
            pickle.dump(res, f)

    if args.total_processes <= 1:
        score_results_dir(args.save_dir, dataset="housecat6d")
    elif args.process_id == 0:
        print(
            f"[housecat6d] Sharded run complete on rank 0. After all ranks finish, score with:\n"
            f"  python eval/eval_housecat6d.py --save-dir {args.save_dir} --eval-only"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
