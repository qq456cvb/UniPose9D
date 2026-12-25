"""Omni6DPose / ROPE AUC@IoU and VUS pose evaluator (Table 2)."""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from numpy import ndarray
from scipy.spatial.transform import Rotation as _Rotation
from tqdm import tqdm

from box3d import Box, IoU
from conventions import ROPE_CATEGORY_SYMMETRIES, ROPE_NAME_TO_CANON

SAMPLE_FRAMES = 50

IOU_AUC_RANGES = [
    (0.25, 1.0, 0.075),
    (0.5, 1.0, 0.005),
    (0.75, 1.0, 0.0025),
]

POSE_AUC_RANGES = [
    ((0.0, 5.0, 0.05), (0.0, 2.0, 0.02)),
    ((0.0, 5.0, 0.05), (0.0, 5.0, 0.05)),
    ((0.0, 10.0, 0.1), (0.0, 2.0, 0.02)),
    ((0.0, 10.0, 0.1), (0.0, 5.0, 0.05)),
]


def _calc_auc(indicator_fn, rng) -> float:
    xs = np.arange(*rng) + rng[2] / 2.0
    ys = np.array([indicator_fn(t) for t in xs])
    return float(np.sum(ys * rng[2]) / (rng[1] - rng[0]) * 100.0)


def _calc_vus(indicator_fn, xrange, yrange) -> float:
    xs = np.mgrid[slice(*xrange), slice(*yrange)].transpose(1, 2, 0) + np.array(
        [xrange[2] / 2.0, yrange[2] / 2.0]
    )
    ys = np.array([[indicator_fn(tx, ty) for (tx, ty) in xraw] for xraw in xs])
    return float(
        np.sum(ys * xrange[2] * yrange[2])
        / (xrange[1] - xrange[0])
        / (yrange[1] - yrange[0])
        * 100.0
    )


@dataclass
class SymLabel:
    any: bool
    x: str
    y: str
    z: str

    def get_only(self, tag: str) -> Optional[str]:
        axes = [a for a in ("x", "y", "z") if getattr(self, a) == tag]
        return axes[0] if len(axes) == 1 else None

    def __str__(self) -> str:
        c_any = (self.x == "any") + (self.y == "any") + (self.z == "any")
        c_quarter = (self.x == "quarter") + (self.y == "quarter") + (self.z == "quarter")
        c_half = (self.x == "half") + (self.y == "half") + (self.z == "half")
        if self.any or c_any > 1 or (c_any > 0 and c_quarter > 0):
            return "any"
        if c_any == 0:
            if c_quarter > 1:
                return "cube"
            if c_quarter == 0:
                if c_half > 1:
                    return "box"
                axis = self.get_only("half")
                return f"{axis}-flip" if axis is not None else "none"
            axis = self.get_only("quarter")
            return f"{axis}-square-tube" if c_half > 0 else f"{axis}-square-pyramid"
        axis = self.get_only("any")
        return f"{axis}-cylinder" if c_half > 0 else f"{axis}-cone"


_AX = {"x": np.array([1, 0, 0]), "y": np.array([0, 1, 0]), "z": np.array([0, 0, 1])}
_ROT90 = {k: _Rotation.from_rotvec(np.pi / 2 * v).as_matrix() for k, v in _AX.items()}
_ROT180 = {k: _Rotation.from_rotvec(np.pi * v).as_matrix() for k, v in _AX.items()}
_QTR = {k: [np.eye(3), _ROT90[k], _ROT180[k], _ROT90[k].T] for k in ("x", "y", "z")}
_CUBE_FLIP = [np.eye(3), _ROT180["x"], _ROT180["y"], _ROT180["z"]]
_CUBE_GROUP = [
    s @ g @ h
    for s in (np.eye(3), _ROT90["x"])
    for g in (_ROT90["x"] @ _ROT90["y"], _ROT90["x"] @ _ROT90["z"], np.eye(3))
    for h in _CUBE_FLIP
]


def _rot_diff_theta(rA: ndarray, rB: ndarray) -> ndarray:
    R = rA @ rB.reshape(-1, 3, 3).transpose(0, 2, 1)
    val = (np.trace(R, axis1=1, axis2=2) - 1.0) / 2.0
    return np.arccos(np.clip(val, -1.0, 1.0))


def _rot_diff_axis(rA: ndarray, rB: ndarray, axis: ndarray) -> ndarray:
    axis = axis.reshape(3)
    y1 = rA.reshape(3, 3) @ axis
    y2 = rB.reshape(-1, 3, 3) @ axis
    val = y2.dot(y1) / (np.linalg.norm(y1) * np.linalg.norm(y2, axis=1))
    return np.arccos(np.clip(val, -1.0, 1.0))


def _rots_of_sym(sym: SymLabel, split: int = 100) -> ndarray:
    symname = str(sym)
    if symname == "cube":
        return np.array(_CUBE_GROUP)
    if symname == "box":
        return np.array(_CUBE_FLIP)
    if symname.endswith("flip"):
        return np.array([np.eye(3), _ROT180[symname[:1]]])
    if symname == "none":
        return np.array([np.eye(3)])
    if symname.endswith("square-tube"):
        return np.array([g @ h for g in _QTR[symname[:1]][:2] for h in _CUBE_FLIP])
    if symname.endswith("square-pyramid"):
        return np.array(_QTR[symname[:1]])
    axis = symname[:1]
    vec = _AX[axis]
    snap = 2.0 * np.pi / split
    rots = np.array([_Rotation.from_rotvec(vec * snap * s).as_matrix() for s in range(split)])
    if symname.endswith("cylinder"):
        half_axis = "x" if axis == "y" else "y"
        rots = np.concatenate([rots, rots @ _ROT180[half_axis]], axis=0)
    return rots


def rot_diff_sym(rA: ndarray, rB: ndarray, sym: SymLabel) -> float:
    rA = rA.reshape(3, 3)
    rB = rB.reshape(3, 3)
    c_any = (sym.x == "any") + (sym.y == "any") + (sym.z == "any")
    symname = str(sym)
    if symname == "any":
        return 0.0
    if c_any == 0:
        rots = _rots_of_sym(sym, split=100)
        return float(np.min(_rot_diff_theta(rA, rB @ rots)))
    axis = sym.get_only("any")
    vec = _AX[axis]
    rB1 = rB[None, ...]
    if symname.endswith("cylinder"):
        half_axis = "x" if axis == "y" else "y"
        t1 = _rot_diff_axis(rA @ _ROT180[half_axis], rB1, vec)[0]
        t2 = _rot_diff_axis(rA, rB1, vec)[0]
        return float(min(t1, t2))
    return float(_rot_diff_axis(rA, rB1, vec)[0])


def parse_sym_info(sym_info_str: str) -> SymLabel:
    if not sym_info_str or sym_info_str == "none":
        return SymLabel(any=False, x="none", y="none", z="none")
    mapping = {"inf": "any", "90": "quarter", "180": "half"}
    vals = {"x": "none", "y": "none", "z": "none"}
    for part in sym_info_str.split("/"):
        if "-" in part:
            axis, kind = part.split("-", 1)
            if axis in vals:
                vals[axis] = mapping.get(kind, "none")
    return SymLabel(any=False, **vals)


def load_pred_csv(filepath: str) -> Dict:
    data = {}
    with open(filepath, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for scene_id, im_id, obj_idx, r_str, t_str, s_str in reader:
            data[(int(scene_id), int(im_id), obj_idx)] = {
                "rotation": np.fromstring(r_str, sep=" ").reshape(3, 3),
                "translation": np.fromstring(t_str, sep=" "),
                "scale": np.fromstring(s_str, sep=" "),
            }
    return data


def load_rope_gt(data_dir: str) -> Dict:
    """Build ROPE ground-truth dict from Omni6DPose/ROPE/*/*_meta.json."""
    base = Path(data_dir)
    rope_dir = base / "ROPE" if (base / "ROPE").is_dir() else base
    if not rope_dir.is_dir():
        raise FileNotFoundError(f"ROPE directory not found under {data_dir}")

    gt_data = {}
    scenes = sorted(d for d in os.listdir(rope_dir) if (rope_dir / d).is_dir())
    for scene in scenes:
        sp = rope_dir / scene
        meta_files = sorted(f for f in os.listdir(sp) if "_meta.json" in f)
        if len(meta_files) >= SAMPLE_FRAMES:
            interval = len(meta_files) / float(SAMPLE_FRAMES)
            indices = sorted(int(round(interval * i)) for i in range(SAMPLE_FRAMES))
            meta_files = [meta_files[idx] for idx in indices]
        scene_id = int(scene)
        for mf in meta_files:
            im_id = int(mf.split("_")[0])
            with (sp / mf).open("r") as f:
                meta = json.load(f)
            for obj_key, obj in meta.get("objects", {}).items():
                raw_cat = obj["meta"]["class_name"]
                canon_cat = ROPE_NAME_TO_CANON.get(raw_cat, raw_cat)
                sym_str = ROPE_CATEGORY_SYMMETRIES.get(
                    raw_cat, ROPE_CATEGORY_SYMMETRIES.get(canon_cat, "none")
                )
                w, x, y, z = obj["quaternion_wxyz"]
                gt_data[(scene_id, im_id, obj_key)] = {
                    "cat_name": canon_cat,
                    "sym_info": sym_str,
                    "rotation": _Rotation.from_quat([x, y, z, w]).as_matrix().astype(np.float64),
                    "translation": np.asarray(obj["translation"], dtype=np.float64),
                    "scale": np.asarray(obj["meta"]["bbox_side_len"], dtype=np.float64),
                }
    return gt_data


_PRED_DATA: Dict = {}
_GT_DATA: Dict = {}


def _init_worker(pred_data: Dict, gt_data: Dict):
    global _PRED_DATA, _GT_DATA
    _PRED_DATA = pred_data
    _GT_DATA = gt_data
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _eval_key(key):
    try:
        pred = _PRED_DATA[key]
        gt = _GT_DATA[key]
        rot_err = rot_diff_sym(pred["rotation"], gt["rotation"], parse_sym_info(gt["sym_info"])) * 180.0 / np.pi
        trans_err = float(np.linalg.norm(pred["translation"] - gt["translation"]))
        try:
            iou_val = IoU(
                Box.from_transformation(pred["rotation"], pred["translation"], pred["scale"]),
                Box.from_transformation(gt["rotation"], gt["translation"], gt["scale"]),
            ).iou()
        except Exception:
            iou_val = 0.0
        return (gt["cat_name"], float(rot_err), trans_err, float(iou_val))
    except Exception:
        return None


def _compute_category_stats(rot_errs: np.ndarray, trans_errs_m: np.ndarray, ious: np.ndarray) -> Dict[str, float]:
    shifts_cm = trans_errs_m * 100.0
    iou_names = ("iou_auc_0.25", "iou_auc_0.5", "iou_auc_0.75")
    pose_names = ("pose_vus_5deg2cm", "pose_vus_5deg5cm", "pose_vus_10deg2cm", "pose_vus_10deg5cm")
    out: Dict[str, float] = {}
    for name, rng in zip(iou_names, IOU_AUC_RANGES):
        out[name] = _calc_auc(lambda t: np.mean(ious > t), rng)
    for name, (xr, yr) in zip(pose_names, POSE_AUC_RANGES):
        out[name] = _calc_vus(lambda td, ts: np.mean((rot_errs < td) & (shifts_cm < ts)), xr, yr)
    return out


def evaluate_rope_predictions(pred_csv: str, data_dir: str, num_workers: int = 10) -> Dict[str, float]:
    """Compute and print ROPE AUC@IoU25/50/75 and VUS@5d2/5d5/10d2/10d5 (Table 2)."""
    pred_data = load_pred_csv(pred_csv)
    gt_data = load_rope_gt(data_dir)
    common_keys = list(set(pred_data.keys()).intersection(gt_data.keys()))
    print(f"[rope] Matched {len(common_keys)}/{len(gt_data)} GT instances (predictions={len(pred_data)})")
    if not common_keys:
        return {}

    category_data: Dict[str, Dict[str, List[float]]] = {}
    if num_workers > 0:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        with Pool(processes=min(num_workers, cpu_count()), initializer=_init_worker, initargs=(pred_data, gt_data)) as pool:
            for item in tqdm(pool.imap_unordered(_eval_key, common_keys, chunksize=256), total=len(common_keys), desc="Scoring ROPE", miniters=1000):
                if item is None:
                    continue
                cat, r_err, t_err, iou = item
                slot = category_data.setdefault(cat, {"r": [], "t": [], "iou": []})
                slot["r"].append(r_err)
                slot["t"].append(t_err)
                slot["iou"].append(iou)
    else:
        _init_worker(pred_data, gt_data)
        for k in tqdm(common_keys, desc="Scoring ROPE", miniters=1000):
            item = _eval_key(k)
            if item is None:
                continue
            cat, r_err, t_err, iou = item
            slot = category_data.setdefault(cat, {"r": [], "t": [], "iou": []})
            slot["r"].append(r_err)
            slot["t"].append(t_err)
            slot["iou"].append(iou)

    per_cat = [
        _compute_category_stats(np.asarray(d["r"]), np.asarray(d["t"]), np.asarray(d["iou"]))
        for d in category_data.values()
        if d["r"]
    ]
    keys = (
        "iou_auc_0.25", "iou_auc_0.5", "iou_auc_0.75",
        "pose_vus_5deg2cm", "pose_vus_5deg5cm", "pose_vus_10deg2cm", "pose_vus_10deg5cm",
    )
    res = {k: float(np.mean([c[k] for c in per_cat])) for k in keys} if per_cat else {k: 0.0 for k in keys}

    print("\nOmni6DPose / ROPE metrics (%):")
    print(f"  AUC@IoU25: {res['iou_auc_0.25']:.1f}  AUC@IoU50: {res['iou_auc_0.5']:.1f}  AUC@IoU75: {res['iou_auc_0.75']:.1f}")
    print(
        f"  VUS@5d2cm: {res['pose_vus_5deg2cm']:.1f}  "
        f"VUS@5d5cm: {res['pose_vus_5deg5cm']:.1f}  "
        f"VUS@10d2cm: {res['pose_vus_10deg2cm']:.1f}  "
        f"VUS@10d5cm: {res['pose_vus_10deg5cm']:.1f}"
    )
    return res
