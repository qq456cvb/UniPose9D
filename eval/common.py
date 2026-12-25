"""Shared inference, depth preprocessing, and sharding utilities for UniPose9D evaluation."""
from __future__ import annotations

import csv
import glob
import sys
from pathlib import Path
from typing import Iterable, Optional, Tuple

import cv2
import numpy as np
import torch
from sklearn.cluster import DBSCAN

from conventions import (  # noqa: F401
    HOUSECAT6D_CATEGORIES,
    NOCS_CATEGORIES,
    PACE_CATEGORIES,
    PACE_TEST_CATEGORIES,
    ROPE_CATEGORY_SYMMETRIES,
    ROPE_NAME_TO_CANON,
    canon_to_pace,
    frame_to_label,
)

ROOT = Path(__file__).resolve().parents[1]
INFER_DIR = ROOT / "infer"
if str(INFER_DIR) not in sys.path:
    sys.path.insert(0, str(INFER_DIR))

from unipose9d_inference import (  # noqa: E402, F401
    DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    aug_bbox_eval,
    crop_resize_by_warp_affine,
    depth_to_pcl,
    get_2d_coord_np,
    load_pose_model,
    resolve_checkpoint,
    resolve_config_path,
    sample_points,
    umeyama_algorithm,
)

# Paper evaluation defaults
IMAGE_SIZE = 448
NUM_POINTS = 1024
RANSAC_MAX_ITERATIONS = 1000


# ---------------------------------------------------------------------------
# Crop windows & depth preprocessing (NOCS REAL275 / HouseCat6D)
# ---------------------------------------------------------------------------
def get_bbox_eval(
    bbox: Iterable[int],
    img_height: int = 480,
    img_width: int = 640,
    max_window: Optional[int] = None,
) -> Tuple[int, int, int, int]:
    """Compute square crop window [rmin, rmax, cmin, cmax] from [y1, x1, y2, x2]."""
    y1, x1, y2, x2 = [int(v) for v in bbox]
    window_size = (max(y2 - y1, x2 - x1) // 40 + 1) * 40
    if max_window is None:
        window_size = min(window_size, img_height - 40, img_width - 40)
    else:
        window_size = min(window_size, max_window)
    center = [(y1 + y2) // 2, (x1 + x2) // 2]
    rmin = center[0] - int(window_size / 2)
    rmax = center[0] + int(window_size / 2)
    cmin = center[1] - int(window_size / 2)
    cmax = center[1] + int(window_size / 2)
    if rmin < 0:
        rmax += -rmin
        rmin = 0
    if cmin < 0:
        cmax += -cmin
        cmin = 0
    if rmax > img_height:
        rmin -= rmax - img_height
        rmax = img_height
    if cmax > img_width:
        cmin -= cmax - img_width
        cmax = img_width
    return rmin, rmax, cmin, cmax


_FULL_KERNEL_5 = np.ones((5, 5), np.uint8)
_FULL_KERNEL_9 = np.ones((9, 9), np.uint8)
_CROSS_KERNEL_3 = np.asarray([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
_CROSS_KERNEL_5 = np.asarray(
    [
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [1, 1, 1, 1, 1],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
    ],
    dtype=np.uint8,
)
_CROSS_KERNEL_7 = np.asarray(
    [
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
    ],
    dtype=np.uint8,
)


def fill_missing(dpt: np.ndarray, cam_scale: float = 1000.0) -> np.ndarray:
    """Multi-scale morphological depth completion (NOCS / HouseCat6D standard)."""
    max_depth = 3.0
    depths_in = np.float32(dpt / cam_scale)
    valid_near = (depths_in > 0.01) & (depths_in <= 0.75)
    valid_med = (depths_in > 0.75) & (depths_in <= 1.5)
    valid_far = depths_in > 1.5

    s1 = np.copy(depths_in)
    valid = s1 > 0.01
    s1[valid] = max_depth - s1[valid]

    dilated_far = cv2.dilate(np.multiply(s1, valid_far), _CROSS_KERNEL_3)
    dilated_med = cv2.dilate(np.multiply(s1, valid_med), _CROSS_KERNEL_5)
    dilated_near = cv2.dilate(np.multiply(s1, valid_near), _CROSS_KERNEL_7)

    s2 = np.copy(s1)
    s2[dilated_far > 0.01] = dilated_far[dilated_far > 0.01]
    s2[dilated_med > 0.01] = dilated_med[dilated_med > 0.01]
    s2[dilated_near > 0.01] = dilated_near[dilated_near > 0.01]

    s3 = cv2.morphologyEx(s2, cv2.MORPH_CLOSE, _FULL_KERNEL_5)

    s4 = np.copy(s3)
    blurred = cv2.medianBlur(s3, 5)
    valid = s3 > 0.01
    s4[valid] = blurred[valid]

    top_mask = np.ones(depths_in.shape, dtype=np.bool_)
    for col in range(s4.shape[1]):
        top_mask[0 : np.argmax(s4[:, col] > 0.01), col] = False

    empty = ~(s4 > 0.01) & top_mask
    dilated = cv2.dilate(s4, _FULL_KERNEL_9)
    s5 = np.copy(s4)
    s5[empty] = dilated[empty]

    top_mask = np.ones(s5.shape, dtype=np.bool_)
    top_rows = np.argmax(s5 > 0.01, axis=0)
    for col in range(s5.shape[1]):
        top_mask[0 : top_rows[col], col] = False

    s7 = np.copy(s5)
    for _ in range(6):
        empty = (s7 < 0.01) & top_mask
        dilated = cv2.dilate(s7, _FULL_KERNEL_5)
        s7[empty] = dilated[empty]

    valid = (s7 > 0.01) & top_mask
    s7[valid] = cv2.medianBlur(s7, 5)[valid]
    s7[valid] = cv2.bilateralFilter(s7, 5, 0.5, 2.0)[valid]

    out = np.copy(s7)
    valid = out > 0.01
    out[valid] = max_depth - out[valid]
    return out * cam_scale


def load_depth_png(depth_path: str) -> Optional[np.ndarray]:
    """Load 16-bit PNG depth (including 3-channel NOCS-encoded depth)."""
    depth = cv2.imread(depth_path, -1)
    if depth is None:
        return None
    if depth.ndim == 3:
        depth16 = depth[:, :, 1].astype(np.uint16) * 256 + depth[:, :, 2].astype(np.uint16)
        return np.where(depth16 == 32001, 0, depth16).astype(np.uint16)
    if depth.ndim == 2 and depth.dtype == np.uint16:
        return depth
    raise ValueError(f"Unsupported depth format for {depth_path}: shape={depth.shape}, dtype={depth.dtype}")


# ---------------------------------------------------------------------------
# Rigid N-hop RANSAC-Umeyama + scale clustering
# ---------------------------------------------------------------------------
def ransac_umeyama_parallel(
    source_points: torch.Tensor,
    target_points: torch.Tensor,
    max_iterations: int = RANSAC_MAX_ITERATIONS,
    threshold: float = 0.01,
    min_inliers: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Parallel GPU rigid RANSAC with batched Kabsch-Umeyama fitting."""
    device = source_points.device
    num_pts = source_points.shape[0]
    if num_pts < min_inliers:
        raise ValueError(f"Not enough points for RANSAC: {num_pts} < {min_inliers}")

    all_indices = torch.randint(0, num_pts, (max_iterations, min_inliers), device=device)
    R_all, t_all, _ = umeyama_algorithm(source_points[all_indices], target_points[all_indices], estimate_scale=False)

    transformed = torch.matmul(source_points.unsqueeze(0), R_all.transpose(1, 2)) + t_all[:, None, :]
    inliers_mask = torch.norm(transformed - target_points.unsqueeze(0), dim=2) < threshold
    best_idx = torch.argmax(inliers_mask.sum(dim=1))
    best_inliers = torch.where(inliers_mask[best_idx])[0]
    best_R, best_t = R_all[best_idx], t_all[best_idx]

    if best_inliers.numel() >= min_inliers:
        try:
            best_R, best_t, _ = umeyama_algorithm(
                source_points[best_inliers], target_points[best_inliers], estimate_scale=False
            )
        except (RuntimeError, ValueError):
            pass

    return best_R, best_t, best_inliers, int(best_inliers.numel())


def dbscan_scale_mean_eval(scales: torch.Tensor, eps_ratio: float = 0.1, min_samples: int = 3) -> torch.Tensor:
    """Cluster per-tuple box sizes by DBSCAN and return the largest cluster mean."""
    if len(scales) < min_samples:
        return torch.mean(scales, dim=0)
    eps = eps_ratio * torch.median(torch.norm(scales, dim=1)).item()
    if eps < 1e-8:
        return torch.mean(scales, dim=0)
    labels = torch.from_numpy(DBSCAN(eps=eps, min_samples=min_samples).fit(scales.detach().cpu().numpy()).labels_).to(scales.device)
    if torch.any(labels >= 0):
        best_label = torch.argmax(torch.bincount(labels[labels >= 0])).item()
        return torch.mean(scales[labels == best_label], dim=0)
    return torch.mean(scales, dim=0)


@torch.no_grad()
def predict_instance_pose(
    rgb: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    intrinsics: np.ndarray,
    model,
    device: torch.device,
    *,
    num_tuples: int = 10000,
    ransac_hops: int = 2,
    scale_clustering: bool = False,
    bbox_max_window: Optional[int] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Run UniPose9D on one RGB-D object instance; returns (R, t, scale) in model frame or None."""
    im_H, im_W = rgb.shape[:2]
    ys, xs = np.argwhere(mask).transpose(1, 0)
    if len(ys) == 0:
        return None

    rmin, rmax, cmin, cmax = get_bbox_eval(
        [np.min(ys), np.min(xs), np.max(ys), np.max(xs)],
        img_height=im_H,
        img_width=im_W,
        max_window=bbox_max_window,
    )
    bbox_center, scale = aug_bbox_eval(np.array([cmin, rmin, cmax, rmax]), im_H, im_W)
    img_sz = (IMAGE_SIZE, IMAGE_SIZE)

    coord_2d = get_2d_coord_np(im_W, im_H).transpose(1, 2, 0)
    roi_coord_2d = crop_resize_by_warp_affine(coord_2d, bbox_center, scale, img_sz, interpolation=cv2.INTER_NEAREST).transpose(2, 0, 1)
    roi_rgb = crop_resize_by_warp_affine(rgb, bbox_center, scale, img_sz, interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1) / 255.0
    roi_mask = crop_resize_by_warp_affine(mask.astype(np.float32), bbox_center, scale, img_sz, interpolation=cv2.INTER_NEAREST)
    roi_depth = crop_resize_by_warp_affine(depth.astype(np.float32), bbox_center, scale, img_sz, interpolation=cv2.INTER_NEAREST)

    roi_valid = roi_mask.astype(bool) & np.isfinite(roi_depth) & (roi_depth > 0)
    if int(np.sum(roi_valid)) <= 1:
        return None

    ys_roi, xs_roi = np.argwhere(roi_valid).transpose(1, 0)
    pcl_in = depth_to_pcl(roi_depth, intrinsics, roi_coord_2d, roi_valid.reshape(-1))
    if len(pcl_in) < 50:
        return None

    ids, pcl_in = sample_points(pcl_in, NUM_POINTS)
    xs_roi, ys_roi = xs_roi[ids], ys_roi[ids]

    pcl_t = torch.from_numpy(pcl_in).float().to(device)
    med = torch.median(pcl_t, dim=0).values
    mad = torch.median(torch.abs(pcl_t - med), dim=0).values
    thr = max(0.01, min(0.05, 0.03 * (4.0 * mad).norm().item()))

    batch = {
        "roi_rgb": torch.from_numpy(roi_rgb).float().unsqueeze(0).to(device),
        "pts": pcl_t.unsqueeze(0),
        "roi_xs": torch.from_numpy(xs_roi).float().unsqueeze(0).to(device),
        "roi_ys": torch.from_numpy(ys_roi).float().unsqueeze(0).to(device),
    }

    preds_coords, preds_scale, _, point_idxs_all = model.sample_joint(batch, num_tuples=num_tuples)
    preds_coords = preds_coords.reshape(-1, 6)
    preds_scale = preds_scale.reshape(-1, 3)
    pidx = point_idxs_all[0]

    in_pairs = torch.stack([pcl_t[pidx[:, 0]], pcl_t[pidx[:, 1]]], dim=1)
    pred_pairs = preds_coords.reshape(-1, 2, 3)
    ratio = torch.norm(in_pairs[:, 1] - in_pairs[:, 0], dim=-1) / torch.clamp_min(
        torch.norm(pred_pairs[:, 1] - pred_pairs[:, 0], dim=-1), 1e-7
    )
    pred_flat = (pred_pairs * ratio[:, None, None]).reshape(-1, 3)
    input_flat = in_pairs.reshape(-1, 3)

    best_R = best_t = best_mask = None
    best_num = -1
    for _ in range(ransac_hops):
        R_est, t_est, inlier_idx, num_inliers = ransac_umeyama_parallel(
            pred_flat, input_flat, max_iterations=RANSAC_MAX_ITERATIONS, threshold=thr, min_inliers=10
        )
        mask_hop = torch.zeros(len(pred_flat) // 2, dtype=torch.bool, device=device)
        if inlier_idx.numel() > 0:
            mask_hop[inlier_idx // 2] = True
        if num_inliers > best_num:
            best_R, best_t, best_mask, best_num = R_est, t_est, mask_hop, num_inliers
        if num_inliers > 0.1 * len(pred_flat):
            thr = 0.05 * torch.mean(preds_scale[mask_hop], dim=0).max().item()
        else:
            thr *= 1.5

    assert best_R is not None and best_t is not None and best_mask is not None
    if scale_clustering and best_mask.any():
        s_vec = dbscan_scale_mean_eval(preds_scale[best_mask])
    else:
        s_vec = torch.mean(preds_scale[best_mask], dim=0) if best_num > 0 else preds_scale[0]

    return (
        best_R.detach().cpu().numpy().astype(np.float32),
        best_t.detach().cpu().numpy().astype(np.float32),
        s_vec.detach().cpu().numpy().astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Sharding & CSV merge helpers
# ---------------------------------------------------------------------------
def should_process_index(index: int, process_id: int, total_processes: int) -> bool:
    return total_processes <= 1 or (index % total_processes) == process_id


def rank_csv_path(base_csv: str, process_id: int, total_processes: int) -> Path:
    p = Path(base_csv)
    if total_processes <= 1:
        return p
    return p.with_name(f"{p.stem}.rank{process_id}{p.suffix}")


def merge_rank_csvs(base_csv: str) -> Path:
    """Merge `<stem>.rank*.csv` shard outputs into `<base_csv>`."""
    p = Path(base_csv)
    pattern = str(p.with_name(f"{p.stem}.rank*{p.suffix}"))
    shard_paths = sorted(glob.glob(pattern))
    if not shard_paths:
        if p.exists():
            return p
        raise FileNotFoundError(f"No shard CSVs matching {pattern} and no merged CSV at {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    header_written = False
    n_rows = 0
    with p.open("w", newline="") as fout:
        writer = csv.writer(fout)
        for sp in shard_paths:
            with open(sp, "r", newline="") as fin:
                reader = csv.reader(fin)
                header = next(reader, None)
                if header and not header_written:
                    writer.writerow(header)
                    header_written = True
                for row in reader:
                    writer.writerow(row)
                    n_rows += 1
    print(f"[merge] Merged {len(shard_paths)} shards ({n_rows} rows) -> {p}")
    return p


def resolve_device(device_arg: str) -> torch.device:
    if device_arg.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_arg)
    return torch.device("cpu")
