#!/usr/bin/env python3
"""
Gradio app for single-object UniPose9D pose estimation with SAM2 and MoGe.

Pipeline: point-prompt SAM2 mask, MoGe depth/intrinsics when missing,
multi-sample RANSAC + DBSCAN pose clustering; scale DBSCAN when scale clustering is enabled.
Scale clustering defaults to on (--no-scale-clustering to disable).
"""
from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path
from typing import Optional, Tuple

import cv2
import gradio as gr
import matplotlib.cm as cm
import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn.functional as F
from sklearn.cluster import DBSCAN

# Ensure `infer/` imports resolve when launched as `python infer/app_unipose9d_pose.py`
_INFER = Path(__file__).resolve().parent
if str(_INFER) not in sys.path:
    sys.path.insert(0, str(_INFER))

from unipose9d_model import BeyondCPPF
from moge_model import load_moge_model, predict_depth_intrinsics
from unipose9d_inference import (
    DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    DEFAULT_MOGE_MODEL,
    DEFAULT_SAM2_MODEL_ID,
    aug_bbox_eval,
    crop_resize_by_warp_affine,
    depth_to_pcl,
    draw_pose,
    get_2d_coord_np,
    get_3d_bbox,
    get_bbox,
    load_pose_model,
    resolve_checkpoint,
    resolve_config_path,
    sample_points,
    transform_coordinates_3d,
)
from sam2_mask import build_sam2_predictor, resolve_sam2_checkpoint, resolve_sam2_config


# ---------------------------------------------------------------------------
# Quaternion / rotation helpers.
# ---------------------------------------------------------------------------
def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    ret[positive_mask] = torch.sqrt(x[positive_mask])
    return ret


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")
    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
        matrix.reshape(batch_dim + (9,)), dim=-1
    )
    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )
    quat_by_rijk = torch.stack(
        [
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )
    flr = torch.tensor(0.1).to(dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))
    return quat_candidates[
        F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :
    ].reshape(batch_dim + (4,))


def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def average_quaternion_batch(Q, weights=None):
    if weights is None:
        weights = torch.ones((Q.shape[0], Q.shape[1]), device=Q.device) / Q.shape[1]
    oriented_Q = ((Q[:, :, 0:1] > 0).float() - 0.5) * 2 * Q
    A = torch.einsum("abi,abk->abik", (oriented_Q, oriented_Q))
    A = torch.sum(torch.einsum("abij,ab->abij", (A, weights)), 1)
    weight_sum = torch.sum(weights, axis=-1)
    A /= weight_sum.reshape(A.shape[0], -1).unsqueeze(-1).repeat(1, 4, 4)
    q_avg = torch.linalg.eigh(A)[1][:, :, -1]
    oriented_q_avg = ((q_avg[:, 0:1] > 0).float() - 0.5) * 2 * q_avg
    return oriented_q_avg


# ---------------------------------------------------------------------------
# Umeyama + parallel RANSAC (with optional scale)
# ---------------------------------------------------------------------------
def umeyama_algorithm(X, Y, estimate_scale=False, allow_reflection=False, eps=1e-9):
    if X.dim() == 2:
        X, Y = X.unsqueeze(0), Y.unsqueeze(0)
        squeeze_out = True
    else:
        squeeze_out = False
    B, N, d = X.shape
    X, Y = X.to(dtype=torch.float64), Y.to(dtype=torch.float64)
    mu_x, mu_y = X.mean(1, keepdim=True), Y.mean(1, keepdim=True)
    Xc, Yc = X - mu_x, Y - mu_y
    Sigma = torch.matmul(Yc.transpose(1, 2), Xc) / N
    U, S, Vh = torch.linalg.svd(Sigma, full_matrices=True)
    V = Vh.transpose(-2, -1)
    det_uv = torch.det(torch.matmul(U, V.transpose(-2, -1)))
    D = torch.eye(d, dtype=torch.float64, device=X.device).expand(B, d, d).clone()
    if not allow_reflection:
        D[:, -1, -1] = det_uv.sign()
    R = U @ D @ V.transpose(-2, -1)
    var_x = (Xc.square().sum(dim=[1, 2]) / N).clamp_min(eps)
    if estimate_scale:
        SD = S * D.diagonal(dim1=-2, dim2=-1)
        s = SD.sum(dim=-1) / var_x
    else:
        s = torch.ones(B, dtype=torch.float64, device=X.device)
    R_mu_x = torch.matmul(R, mu_x.squeeze(1).unsqueeze(-1)).squeeze(-1)
    t = mu_y.squeeze(1) - s.unsqueeze(-1) * R_mu_x
    if squeeze_out:
        return R[0].float(), t[0].float(), s[0].float()
    return R.float(), t.float(), s.float()


def ransac_umeyama_parallel(
    source_points,
    target_points,
    max_iterations=1024,
    threshold=0.01,
    min_inliers=10,
    estimate_scale=False,
    allow_reflection=False,
):
    if source_points.shape != target_points.shape or source_points.shape[1] != 3:
        raise ValueError("source_points and target_points must be (N, 3).")
    device = source_points.device
    N = source_points.shape[0]
    if N < min_inliers:
        raise ValueError(f"Not enough points: {N} < {min_inliers}")
    min_sample_size = max(3, min_inliers)
    all_indices = torch.randint(0, N, (max_iterations, min_sample_size), device=device)
    src_subsets = source_points[all_indices]
    tgt_subsets = target_points[all_indices]
    R_all, t_all, s_all = umeyama_algorithm(src_subsets, tgt_subsets, estimate_scale, allow_reflection)
    src_exp = source_points.unsqueeze(0)
    tgt_exp = target_points.unsqueeze(0)
    transformed = s_all[:, None, None] * torch.matmul(src_exp, R_all.transpose(1, 2)) + t_all[:, None, :]
    dists = torch.norm(transformed - tgt_exp, dim=2)
    inlier_mask = dists < threshold
    inlier_counts = inlier_mask.sum(dim=1)
    best_idx = torch.argmax(inlier_counts)
    best_inliers = torch.where(inlier_mask[best_idx])[0]
    best_R, best_t, best_s = R_all[best_idx], t_all[best_idx], s_all[best_idx]
    if best_inliers.numel() >= min_inliers:
        try:
            best_R, best_t, best_s = umeyama_algorithm(
                source_points[best_inliers],
                target_points[best_inliers],
                estimate_scale,
                allow_reflection,
            )
        except (RuntimeError, ValueError):
            pass
    return best_R, best_t, best_s, best_inliers, int(best_inliers.numel())


# ---------------------------------------------------------------------------
# Depth visualization & 3D view
# ---------------------------------------------------------------------------
def depth_to_viridis(depth: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    d_min, d_max = float(depth[valid].min()), float(depth[valid].max())
    norm = np.zeros_like(depth, dtype=np.float32)
    denom = d_max - d_min if d_max > d_min else 1e-8
    norm[valid] = (depth[valid] - d_min) / denom
    colored = (cm.viridis(norm)[:, :, :3] * 255).astype(np.uint8)
    colored[~valid] = 0
    return colored


def create_3d_view(
    pcl: np.ndarray,
    rgb_colors: Optional[np.ndarray] = None,
    bbox_corners_3d: Optional[np.ndarray] = None,
    axes_3d: Optional[np.ndarray] = None,
    max_points: int = 10000,
) -> go.Figure:
    if len(pcl) > max_points:
        idx = np.random.choice(len(pcl), max_points, replace=False)
        pcl_sub = pcl[idx]
        rgb_sub = rgb_colors[idx] if rgb_colors is not None else None
    else:
        pcl_sub = pcl
        rgb_sub = rgb_colors

    if rgb_sub is not None:
        colors = [f"rgb({r},{g},{b})" for r, g, b in rgb_sub]
    else:
        colors = pcl_sub[:, 2].tolist()

    traces = [
        go.Scatter3d(
            x=pcl_sub[:, 0].tolist(),
            y=pcl_sub[:, 1].tolist(),
            z=pcl_sub[:, 2].tolist(),
            mode="markers",
            marker=dict(size=1.5, color=colors, opacity=0.8),
            name="Point Cloud",
        )
    ]

    if bbox_corners_3d is not None:
        edges = [
            (0, 1),
            (1, 3),
            (3, 2),
            (2, 0),
            (4, 5),
            (5, 7),
            (7, 6),
            (6, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ]
        bx, by, bz = [], [], []
        for i, j in edges:
            bx += [bbox_corners_3d[i, 0], bbox_corners_3d[j, 0], None]
            by += [bbox_corners_3d[i, 1], bbox_corners_3d[j, 1], None]
            bz += [bbox_corners_3d[i, 2], bbox_corners_3d[j, 2], None]
        traces.append(
            go.Scatter3d(
                x=bx,
                y=by,
                z=bz,
                mode="lines",
                line=dict(color="yellow", width=5),
                name="3D Bbox",
            )
        )

    if axes_3d is not None:
        origin = axes_3d[0]
        x_tip = axes_3d[3]
        y_tip = axes_3d[2]
        z_tip = axes_3d[1]
        for tip, color, label in [
            (x_tip, "red", "X axis"),
            (y_tip, "green", "Y axis"),
            (z_tip, "blue", "Z axis"),
        ]:
            traces.append(
                go.Scatter3d(
                    x=[origin[0], tip[0]],
                    y=[origin[1], tip[1]],
                    z=[origin[2], tip[2]],
                    mode="lines",
                    line=dict(color=color, width=6),
                    name=label,
                )
            )

    fig = go.Figure(data=traces)
    fig.update_layout(
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, b=0, t=30),
        height=500,
        legend=dict(x=0, y=1),
    )
    return fig


# ---------------------------------------------------------------------------
def _dbscan_scale_mean(
    scales: torch.Tensor,
    eps_ratio: float = 0.1,
    min_samples: int = 3,
) -> torch.Tensor:
    if len(scales) < min_samples:
        return torch.mean(scales, dim=0)
    norms = torch.norm(scales, dim=1)
    eps = eps_ratio * torch.median(norms).item()
    if eps < 1e-8:
        return torch.mean(scales, dim=0)
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(scales.cpu().numpy())
    labels = torch.from_numpy(db.labels_)
    if torch.any(labels >= 0):
        bins = torch.bincount(labels[labels >= 0])
        best_label = torch.argmax(bins).item()
        return torch.mean(scales[labels == best_label], dim=0)
    return torch.mean(scales, dim=0)


@torch.no_grad()
def estimate_pose_single_mask(
    rgb: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    intrinsics: np.ndarray,
    model: BeyondCPPF,
    device: torch.device | str,
    num_tuples: int = 1000,
    n_pts: int = 1024,
    img_size: Tuple[int, int] = (448, 448),
    nocs_repeat_num: int = 10,
    ransac_hops: int = 2,
    ransac_max_iterations: int = 100,
    ransac_scale: bool = False,
    retain_ratio: float = 0.4,
    clustering: bool = True,
    clustering_eps: float = 0.05,
    clustering_minpts: float = 0.1667,
    scale_clustering: bool = False,
):
    if isinstance(device, str):
        device = torch.device(device)
    im_H, im_W = rgb.shape[:2]

    ys, xs = np.argwhere(mask).transpose(1, 0)
    if len(ys) == 0:
        return None

    rmin, rmax, cmin, cmax = np.min(ys), np.max(ys), np.min(xs), np.max(xs)
    rmin, rmax, cmin, cmax = get_bbox([rmin, cmin, rmax, cmax], im_H, im_W)
    bbox_xyxy = np.array([cmin, rmin, cmax, rmax])
    bbox_center, scale_bb = aug_bbox_eval(bbox_xyxy, im_H, im_W)

    coord_2d = get_2d_coord_np(im_W, im_H).transpose(1, 2, 0)
    roi_coord_2d = crop_resize_by_warp_affine(
        coord_2d, bbox_center, scale_bb, img_size, interpolation=cv2.INTER_NEAREST
    ).transpose(2, 0, 1)

    roi_rgb_raw = crop_resize_by_warp_affine(
        rgb, bbox_center, scale_bb, img_size, interpolation=cv2.INTER_LINEAR
    )
    roi_rgb_chw = roi_rgb_raw.transpose(2, 0, 1) / 255.0

    roi_mask = crop_resize_by_warp_affine(
        mask.astype(np.float32), bbox_center, scale_bb, img_size, interpolation=cv2.INTER_NEAREST
    )
    roi_depth = crop_resize_by_warp_affine(
        depth.astype(np.float32), bbox_center, scale_bb, img_size, interpolation=cv2.INTER_NEAREST
    )

    depth_valid = np.isfinite(roi_depth) & (roi_depth > 0)
    roi_m_d_valid = roi_mask.astype(bool) & depth_valid
    if np.sum(roi_m_d_valid) <= 1:
        return None

    valid = roi_m_d_valid.reshape(-1)
    ys_roi, xs_roi = np.argwhere(roi_m_d_valid).transpose(1, 0)
    pcl_in = depth_to_pcl(roi_depth, intrinsics, roi_coord_2d, valid)
    if len(pcl_in) < 50:
        return None

    ids, pcl_in = sample_points(pcl_in, n_pts)
    xs_roi, ys_roi = xs_roi[ids], ys_roi[ids]

    pcl_tensor = torch.from_numpy(pcl_in).float().to(device)
    median_center = torch.median(pcl_tensor, dim=0).values
    mad_per_axis = torch.median(torch.abs(pcl_tensor - median_center), dim=0).values
    obj_diameter = (4.0 * mad_per_axis).norm().item()
    initial_thr = max(0.01, min(0.05, 0.03 * obj_diameter))

    data_dict = {
        "roi_rgb": torch.from_numpy(roi_rgb_chw).float().unsqueeze(0).to(device),
        "pts": torch.from_numpy(pcl_in).float().unsqueeze(0).to(device),
        "roi_xs": torch.from_numpy(xs_roi).float().unsqueeze(0).to(device),
        "roi_ys": torch.from_numpy(ys_roi).float().unsqueeze(0).to(device),
    }

    tuple_w = model.num_more + 2

    if nocs_repeat_num > 1:
        candidate_R, candidate_T, candidate_scale_vec, candidate_loss = [], [], [], []
        point_descs = model.extract_point_descs(data_dict)

        for _ in range(nocs_repeat_num):
            point_idxs_all_i = torch.randint(0, len(pcl_in), (num_tuples, tuple_w), device=device)
            preds_coords_i, preds_scale_i, _feat_i, point_idxs_all_i = model.sample_joint(
                data_dict, point_descs=point_descs, point_idxs_all=point_idxs_all_i.unsqueeze(0)
            )

            preds_coords_i = preds_coords_i.reshape(-1, 6)
            preds_scale_i = preds_scale_i.reshape(-1, 3)

            input_points_i = torch.from_numpy(pcl_in).float().to(device).unsqueeze(0)
            input_pairs_i = torch.stack(
                [
                    input_points_i[0][point_idxs_all_i[0, :, 0]],
                    input_points_i[0][point_idxs_all_i[0, :, 1]],
                ],
                dim=1,
            )
            input_pairs_flat_i = input_pairs_i.reshape(-1, 3)

            if ransac_scale:
                pred_pairs_flat_i = preds_coords_i.reshape(-1, 3)
            else:
                pred_pairs_coords_i = preds_coords_i.reshape(-1, 2, 3)
                scale_i = torch.norm(input_pairs_i[:, 1] - input_pairs_i[:, 0], dim=-1) / torch.maximum(
                    torch.norm(pred_pairs_coords_i[:, 1] - pred_pairs_coords_i[:, 0], dim=-1),
                    torch.tensor(1e-7, device=device),
                )
                pred_pairs_flat_i = (pred_pairs_coords_i * scale_i[:, None, None]).reshape(-1, 3)

            best_R_i, best_T_i, best_s_i = None, None, None
            best_num_i, best_mask_i = -1, None
            thr_i = initial_thr
            for _hop in range(ransac_hops):
                R_est, T_est, s_est, inlier_idx, n_inl = ransac_umeyama_parallel(
                    pred_pairs_flat_i,
                    input_pairs_flat_i,
                    max_iterations=ransac_max_iterations,
                    threshold=thr_i,
                    min_inliers=10,
                    estimate_scale=ransac_scale,
                )
                mask_hop = torch.zeros(len(pred_pairs_flat_i) // 2, dtype=torch.bool, device=device)
                if inlier_idx.numel() > 0:
                    mask_hop[inlier_idx // 2] = True
                if n_inl > best_num_i:
                    best_R_i, best_T_i, best_s_i = R_est, T_est, s_est
                    best_num_i = n_inl
                    best_mask_i = mask_hop
                if n_inl > 0.1 * len(pred_pairs_flat_i):
                    if ransac_scale:
                        thr_i = s_est.item() * 0.1
                    else:
                        thr_i = 0.05 * torch.mean(preds_scale_i[mask_hop], dim=0).max().item()
                else:
                    thr_i *= 1.5

            if best_mask_i is None:
                best_mask_i = torch.zeros(len(pred_pairs_flat_i) // 2, dtype=torch.bool, device=device)
            if best_R_i is None:
                continue

            if ransac_scale:
                pred_world_i = (best_R_i @ pred_pairs_flat_i[::2][best_mask_i].T).T * best_s_i + best_T_i
            else:
                pred_world_i = (best_R_i @ pred_pairs_flat_i[::2][best_mask_i].T).T + best_T_i
            gt_world_i = input_pairs_flat_i[::2][best_mask_i]
            mse_i = (
                torch.mean(torch.sum((pred_world_i - gt_world_i) ** 2, dim=1)).item()
                if best_mask_i.any()
                else 1e6
            )

            if ransac_scale:
                if scale_clustering:
                    ps = _dbscan_scale_mean(preds_scale_i[best_mask_i])
                else:
                    ps = torch.mean(preds_scale_i[best_mask_i], dim=0) if best_num_i > 0 else preds_scale_i[0]
                fsv = (ps / ps.max()) * best_s_i.item()
            else:
                if scale_clustering:
                    ps = _dbscan_scale_mean(preds_scale_i[best_mask_i])
                else:
                    ps = torch.mean(preds_scale_i[best_mask_i], dim=0) if best_num_i > 0 else preds_scale_i[0]
                fsv = ps

            candidate_R.append(best_R_i)
            candidate_T.append(best_T_i)
            candidate_scale_vec.append(fsv)
            candidate_loss.append(mse_i)

        if len(candidate_R) == 0:
            return None

        candidate_R = torch.stack(candidate_R)
        candidate_T = torch.stack(candidate_T)
        candidate_scale_vec = torch.stack(candidate_scale_vec)
        candidate_loss = torch.tensor(candidate_loss, dtype=torch.float32, device=device)

        retain_num = max(1, int(retain_ratio * len(candidate_R)))
        order = torch.argsort(candidate_loss)[:retain_num]
        R_sel, T_sel, S_sel = candidate_R[order], candidate_T[order], candidate_scale_vec[order]

        if clustering and len(R_sel) > 1:
            quats_wxyz = matrix_to_quaternion(R_sel)
            pairwise_dist = 1 - torch.sum(quats_wxyz.unsqueeze(0) * quats_wxyz.unsqueeze(1), dim=2) ** 2
            min_samples = int(max(1, clustering_minpts * len(R_sel)))
            db = DBSCAN(eps=clustering_eps, min_samples=min_samples).fit(pairwise_dist.cpu().numpy())
            labels = torch.from_numpy(db.labels_)
            if torch.any(labels >= 0):
                bins = torch.bincount(labels[labels >= 0])
                best_label = torch.argmax(bins)
                cluster_mask = labels == best_label
                agg_quat = average_quaternion_batch(quats_wxyz[cluster_mask].unsqueeze(0))[0]
                T_agg = torch.mean(T_sel[cluster_mask], dim=0).cpu().numpy()
                S_agg = torch.mean(S_sel[cluster_mask], dim=0).cpu().numpy()
                RT = np.eye(4, dtype=np.float32)
                RT[:3, :3] = quaternion_to_matrix(agg_quat).cpu().numpy()
                RT[:3, 3] = T_agg
                if np.any(~np.isfinite(RT)) or np.any(~np.isfinite(S_agg)):
                    return None
                return RT, S_agg

        RT = np.eye(4, dtype=np.float32)
        RT[:3, :3] = R_sel[0].cpu().numpy()
        RT[:3, 3] = T_sel[0].cpu().numpy()
        S_out = S_sel[0].cpu().numpy()
        if np.any(~np.isfinite(RT)) or np.any(~np.isfinite(S_out)):
            return None
        return RT, S_out

    preds_coords, preds_scale, _feat, point_idxs_all = model.sample_joint(data_dict, num_tuples=num_tuples)

    preds_coords = preds_coords.reshape(-1, 6)
    preds_scale = preds_scale.reshape(-1, 3)
    point_idxs_all = point_idxs_all[0]

    input_points = torch.from_numpy(pcl_in).float().to(device).unsqueeze(0)
    input_pairs = torch.stack(
        [input_points[0][point_idxs_all[:, 0]], input_points[0][point_idxs_all[:, 1]]], dim=1
    )
    input_pairs_flat = input_pairs.reshape(-1, 3)

    if ransac_scale:
        pred_pairs_flat = preds_coords.reshape(-1, 3)
    else:
        pred_pairs_coords = preds_coords.reshape(-1, 2, 3)
        sc = torch.norm(input_pairs[:, 1] - input_pairs[:, 0], dim=-1) / torch.maximum(
            torch.norm(pred_pairs_coords[:, 1] - pred_pairs_coords[:, 0], dim=-1),
            torch.tensor(1e-7, device=device),
        )
        pred_pairs_flat = (pred_pairs_coords * sc[:, None, None]).reshape(-1, 3)

    best_R, best_T, best_s = None, None, None
    best_num, best_mask = -1, None
    thr = initial_thr
    for _hop in range(ransac_hops):
        R_est, T_est, s_est, inlier_idx, n_inl = ransac_umeyama_parallel(
            pred_pairs_flat,
            input_pairs_flat,
            max_iterations=ransac_max_iterations,
            threshold=thr,
            min_inliers=10,
            estimate_scale=ransac_scale,
        )
        mask_hop = torch.zeros(len(pred_pairs_flat) // 2, dtype=torch.bool, device=device)
        if inlier_idx.numel() > 0:
            mask_hop[inlier_idx // 2] = True
        if n_inl > best_num:
            best_R, best_T, best_s = R_est, T_est, s_est
            best_num = n_inl
            best_mask = mask_hop
        if n_inl > 0.1 * len(pred_pairs_flat):
            if ransac_scale:
                thr = s_est.item() * 0.1
            else:
                thr = 0.05 * torch.mean(preds_scale[mask_hop], dim=0).max().item()
        else:
            thr *= 1.5

    if best_mask is None or best_R is None:
        return None

    RT = np.eye(4, dtype=np.float32)
    RT[:3, :3] = best_R.cpu().numpy()
    RT[:3, 3] = best_T.cpu().numpy()
    if scale_clustering:
        pred_sc = _dbscan_scale_mean(preds_scale[best_mask])
    else:
        pred_sc = torch.mean(preds_scale[best_mask], dim=0) if best_num > 0 else preds_scale[0]
    if ransac_scale:
        final_sc = (pred_sc / pred_sc.max() * best_s.item()).cpu().numpy()
    else:
        final_sc = pred_sc.cpu().numpy()
    if np.any(~np.isfinite(RT)) or np.any(~np.isfinite(final_sc)):
        return None
    return RT, final_sc


# ---------------------------------------------------------------------------
_MODELS: dict = {}
_SAM2_LOCK = threading.Lock()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_models(
    checkpoint_path: Path,
    config_path: Path,
    sam2_model_id: str,
    moge_model_name: str,
    scene_scale: float,
    scale_clustering: bool,
):
    device = get_device()

    if "pose_model" not in _MODELS:
        print(f"[init] Loading pose model from {checkpoint_path} ...")
        pose_model, cfg = load_pose_model(checkpoint_path, config_path, device)
        _MODELS["pose_model"] = pose_model
        _MODELS["pose_cfg"] = cfg

    if "sam2_predictor" not in _MODELS:
        sam2_ckpt, downloaded = resolve_sam2_checkpoint(sam2_model_id)
        if downloaded:
            print(f"[init] Downloaded SAM2 checkpoint to {sam2_ckpt}.")
        sam2_cfg = resolve_sam2_config(sam2_model_id)
        print(f"[init] Loading SAM2 ({sam2_model_id}) ...")
        _MODELS["sam2_predictor"] = build_sam2_predictor(sam2_ckpt, sam2_cfg, device)

    if "moge_model" not in _MODELS:
        print(f"[init] Loading MoGe: {moge_model_name} ...")
        _MODELS["moge_model"] = load_moge_model(moge_model_name, device)

    _MODELS["device"] = device
    _MODELS["scene_scale"] = scene_scale
    _MODELS["scale_clustering"] = scale_clustering
    print("[init] All models loaded.")


def resize_image(rgb, max_size=(1024, 1024), min_size=None):
    h, w = rgb.shape[:2]
    max_h, max_w = max_size
    s = min(max_h / h, max_w / w)
    if s < 1.0:
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)
        h, w = rgb.shape[:2]
    if min_size is not None:
        min_h, min_w = min_size
        s_up = min(min_h / h, min_w / w)
        if s_up > 1.0:
            rgb = cv2.resize(rgb, (int(w * s_up), int(h * s_up)), interpolation=cv2.INTER_LINEAR)
    return rgb


def predict_mask(image_rgb: np.ndarray, points: list) -> np.ndarray:
    predictor = _MODELS["sam2_predictor"]
    px = np.array([[p[0], p[1]] for p in points], dtype=np.float32)
    labels = np.array([p[2] for p in points], dtype=np.int32)
    # SAM2ImagePredictor keeps the current image on the predictor instance.
    # The model is shared across sessions, so guard set_image/predict as one unit.
    with _SAM2_LOCK:
        predictor.set_image(image_rgb)
        masks, scores, _ = predictor.predict(
            point_coords=px,
            point_labels=labels,
            box=None,
            multimask_output=True,
        )
    if masks.ndim == 4:
        masks = masks.squeeze(1)
    best_idx = int(np.argmax(scores))
    return masks[best_idx].astype(bool)


def predict_depth_intrinsics_scaled(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    moge = _MODELS["moge_model"]
    scene_scale = float(_MODELS["scene_scale"])
    depth, K = predict_depth_intrinsics(moge, image_rgb)
    depth = depth * scene_scale
    depth[~np.isfinite(depth)] = 0.0
    return depth, K


def _visualize_points(rgb, points, mask=None):
    vis = rgb.copy()
    if mask is not None:
        overlay = vis.copy()
        overlay[mask] = (np.array([0, 200, 255]) * 0.4 + overlay[mask] * 0.6).astype(np.uint8)
        vis = overlay
    for px, py, label in points:
        color = (0, 200, 0) if label == 1 else (255, 0, 0)
        cv2.circle(vis, (int(px), int(py)), 6, color, -1)
        cv2.circle(vis, (int(px), int(py)), 8, (255, 255, 255), 2)
    return vis


IMAGE_DISPLAY_HEIGHT = 480
IMAGE_DISPLAY_WIDTH = 640


def on_image_upload(image_np):
    if image_np is None:
        return None, None, "Upload an image to start.", gr.update(interactive=False), None, None, {}
    rgb = image_np[..., :3]
    raw_h, raw_w = rgb.shape[:2]
    rgb = resize_image(rgb, max_size=(1024, 1024), min_size=(IMAGE_DISPLAY_HEIGHT, IMAGE_DISPLAY_WIDTH))
    resized_h, resized_w = rgb.shape[:2]
    session_state = {
        "rgb": rgb,
        "raw_image_size": (raw_h, raw_w),
        "resized_image_size": (resized_h, resized_w),
        "points": [],
    }
    return (
        rgb,
        rgb,
        "Image loaded. Click on the object to add point prompts for segmentation.",
        gr.update(interactive=False),
        None,
        None,
        session_state,
    )


def _run_sam_and_visualize(session_state: dict):
    rgb = session_state["rgb"]
    points = session_state.get("points", [])
    if len(points) == 0:
        session_state.pop("mask", None)
        return (
            rgb.copy(),
            "No points yet. Click on the image to add point prompts.",
            gr.update(interactive=False),
            session_state,
        )
    try:
        mask = predict_mask(rgb, points)
    except Exception as e:
        vis = _visualize_points(rgb, points)
        return vis, f"SAM2 mask prediction failed: {e}", gr.update(interactive=False), session_state
    session_state["mask"] = mask
    if mask.sum() < 100:
        vis = _visualize_points(rgb, points)
        return (
            vis,
            "Mask too small – try adding more positive points or removing negative ones.",
            gr.update(interactive=False),
            session_state,
        )
    vis = _visualize_points(rgb, points, mask=mask)
    n_pos = sum(1 for p in points if p[2] == 1)
    n_neg = sum(1 for p in points if p[2] == 0)
    info = (
        f"Segmentation updated. Mask pixels: {int(mask.sum())}\n"
        f"Points: {n_pos} positive (green), {n_neg} negative (red)\n"
        f'Add more points to refine, or click "Confirm & Estimate Pose".'
    )
    return vis, info, gr.update(interactive=True), session_state


def on_image_click(_image_np, point_mode, session_state, evt: gr.SelectData):
    session_state = session_state or {}
    if "rgb" not in session_state:
        return _image_np, "Please upload an image first.", gr.update(interactive=False), session_state
    rgb = session_state["rgb"]
    x, y = evt.index
    H, W = rgb.shape[:2]
    x = max(0, min(W - 1, int(round(x))))
    y = max(0, min(H - 1, int(round(y))))
    label = 1 if point_mode == "Positive (include)" else 0
    if "points" not in session_state:
        session_state["points"] = []
    session_state["points"].append((x, y, label))
    return _run_sam_and_visualize(session_state)


def on_undo_point(session_state):
    session_state = session_state or {}
    if "rgb" not in session_state:
        return None, "Please upload an image first.", gr.update(interactive=False), session_state
    points = session_state.get("points", [])
    if len(points) > 0:
        points.pop()
        session_state["points"] = points
    return _run_sam_and_visualize(session_state)


def on_clear_points(session_state):
    session_state = session_state or {}
    if "rgb" not in session_state:
        return None, "Please upload an image first.", gr.update(interactive=False), session_state
    session_state["points"] = []
    session_state.pop("mask", None)
    rgb = session_state["rgb"]
    return (
        rgb,
        "All points cleared. Click on the image to start again.",
        gr.update(interactive=False),
        session_state,
    )


def on_confirm_pose(depth_file, depth_scale, fx_in, fy_in, cx_in, cy_in, session_state):
    session_state = session_state or {}
    if "rgb" not in session_state or "mask" not in session_state:
        return None, None, None, "No mask available. Please click on the image first.", session_state
    rgb = session_state["rgb"]
    mask = session_state["mask"]
    points = session_state.get("points", [])
    H, W = rgb.shape[:2]
    device = _MODELS["device"]
    model = _MODELS["pose_model"]
    cfg = _MODELS["pose_cfg"]
    scale_clustering = bool(_MODELS["scale_clustering"])

    user_intrinsics = None
    if (
        all(v is not None for v in (fx_in, fy_in, cx_in, cy_in))
        and float(fx_in) > 0
        and float(fy_in) > 0
    ):
        user_intrinsics_raw = np.array(
            [[float(fx_in), 0.0, float(cx_in)], [0.0, float(fy_in), float(cy_in)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        raw_h, raw_w = session_state.get("raw_image_size", (H, W))
        sx = W / float(raw_w) if raw_w else 1.0
        sy = H / float(raw_h) if raw_h else 1.0
        user_intrinsics = user_intrinsics_raw.copy()
        user_intrinsics[0, 0] *= sx
        user_intrinsics[1, 1] *= sy
        user_intrinsics[0, 2] *= sx
        user_intrinsics[1, 2] *= sy

    need_moge = (user_intrinsics is None) or (depth_file is None)
    if need_moge and "moge_depth" not in session_state:
        try:
            moge_depth, moge_K = predict_depth_intrinsics_scaled(rgb)
            session_state["moge_depth"] = moge_depth
            session_state["moge_intrinsics"] = moge_K
        except Exception as e:
            if user_intrinsics is None:
                return rgb, None, None, f"MoGe depth / intrinsics estimation failed: {e}", session_state
            if depth_file is None:
                return rgb, None, None, f"MoGe depth estimation failed: {e}", session_state

    K = (
        user_intrinsics
        if user_intrinsics is not None
        else session_state.get("moge_intrinsics", session_state.get("intrinsics"))
    )
    if K is None or K[0, 0] == 0 or K[1, 1] == 0:
        return (
            rgb,
            None,
            None,
            "Camera intrinsics unavailable or invalid (zero focal length). Please provide intrinsics or re-upload.",
            session_state,
        )
    intrinsics_label = "user-provided (scaled from raw upload)" if user_intrinsics is not None else "MoGe (predicted)"
    session_state["intrinsics"] = K

    depth_source_label = "MoGe (predicted)"
    if depth_file is not None:
        raw = cv2.imread(depth_file, cv2.IMREAD_UNCHANGED)
        if raw is not None:
            scale = float(depth_scale) if depth_scale else 1.0
            uploaded = raw.astype(np.float32) * scale
            if uploaded.ndim == 3:
                uploaded = uploaded[:, :, 0]
            if uploaded.shape[:2] != (H, W):
                uploaded = cv2.resize(uploaded, (W, H), interpolation=cv2.INTER_NEAREST)
            depth = uploaded
            depth_source_label = "uploaded"
        else:
            depth = session_state["moge_depth"]
    else:
        depth = session_state["moge_depth"]

    session_state["depth"] = depth
    depth_viz = depth_to_viridis(depth)

    img_size_cfg = int(cfg.get("image_size", 448))
    try:
        result = estimate_pose_single_mask(
            rgb,
            depth,
            mask,
            K.astype(np.float32),
            model,
            device,
            num_tuples=3000,
            n_pts=1024,
            img_size=(img_size_cfg, img_size_cfg),
            nocs_repeat_num=50,
            ransac_hops=3,
            ransac_max_iterations=1000,
            ransac_scale=False,
            retain_ratio=0.4,
            clustering=True,
            clustering_eps=0.05,
            clustering_minpts=0.1667,
            scale_clustering=scale_clustering,
        )
    except Exception as e:
        return rgb, depth_viz, None, f"Pose estimation failed: {e}", session_state

    if result is None:
        return rgb, depth_viz, None, "Pose estimation returned no result – try a different object.", session_state

    RT, pred_scale = result
    rot = RT[:3, :3]
    trans = RT[:3, 3]

    vis = _visualize_points(rgb, points, mask=mask)
    vis = draw_pose(vis, K.astype(np.float32), rot, trans, pred_scale, color=(255, 255, 0))

    fig_3d = None
    ys_full, xs_full = np.mgrid[:H, :W]
    valid_3d = mask & np.isfinite(depth) & (depth > 0)
    if valid_3d.any() and K[0, 0] != 0 and K[1, 1] != 0:
        cx, cy = K[0, 2], K[1, 2]
        fx, fy = K[0, 0], K[1, 1]
        d_v = depth[valid_3d].astype(np.float32)
        x_v = (xs_full[valid_3d].astype(np.float32) - cx) * d_v / fx
        y_v = (ys_full[valid_3d].astype(np.float32) - cy) * d_v / fy
        pcl_viz = np.stack([x_v, y_v, d_v], axis=-1)
        rgb_viz = rgb[valid_3d]

        scale_norm = np.linalg.norm(pred_scale)
        mat = np.eye(4, dtype=np.float32)
        mat[:3, :3] = rot * scale_norm
        mat[:3, 3] = trans
        bbox_3d = get_3d_bbox(pred_scale / scale_norm, 0)
        bbox_cam = transform_coordinates_3d(bbox_3d, mat)
        bbox_corners = bbox_cam.T

        xyz_axis = 0.3 * np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]]).T.astype(np.float32)
        axes_cam = transform_coordinates_3d(xyz_axis, mat).T

        fig_3d = create_3d_view(
            pcl_viz,
            rgb_colors=rgb_viz,
            bbox_corners_3d=bbox_corners,
            axes_3d=axes_cam,
        )

    info = (
        "Pose estimated successfully.\n"
        f"  Translation: [{trans[0]:.4f}, {trans[1]:.4f}, {trans[2]:.4f}]\n"
        f"  Scale: [{pred_scale[0]:.4f}, {pred_scale[1]:.4f}, {pred_scale[2]:.4f}]\n"
        "  Rotation matrix:\n"
        f"    [{rot[0,0]:.4f}, {rot[0,1]:.4f}, {rot[0,2]:.4f}]\n"
        f"    [{rot[1,0]:.4f}, {rot[1,1]:.4f}, {rot[1,2]:.4f}]\n"
        f"    [{rot[2,0]:.4f}, {rot[2,1]:.4f}, {rot[2,2]:.4f}]\n"
        f"  Mask pixels: {int(mask.sum())}\n"
        f"  Depth source: {depth_source_label}\n"
        f"  Intrinsics: {intrinsics_label}"
    )
    return vis, depth_viz, fig_3d, info, session_state


def build_ui():
    with gr.Blocks(title="6D Pose Estimation", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 6D Object Pose Estimation
            **Upload an image**, then **click on the object** to add point prompts.
            Use **Positive** points to include regions, **Negative** points to exclude.
            Optionally upload a **depth image** and/or provide **camera intrinsics** — otherwise MoGe predicts both automatically.
            Review the mask, then click **Confirm & Estimate Pose** to run pose estimation.

            Uses **SAM2**, **MoGe**, and **BeyondCPPF** with multi-sample RANSAC + DBSCAN (scale clustering on by default).
            """
        )
        with gr.Row():
            with gr.Column(scale=3):
                input_image = gr.Image(
                    label="Upload Image & Click to Add Points",
                    type="numpy",
                    interactive=True,
                    height=IMAGE_DISPLAY_HEIGHT,
                    width=IMAGE_DISPLAY_WIDTH,
                )
            with gr.Column(scale=3):
                output_image = gr.Image(
                    label="Result",
                    type="numpy",
                    interactive=False,
                    height=IMAGE_DISPLAY_HEIGHT,
                    width=IMAGE_DISPLAY_WIDTH,
                )

        with gr.Accordion("Optional: Depth Image & Camera Intrinsics", open=False):
            with gr.Row():
                depth_file = gr.File(
                    label="Depth Image (16-bit PNG, EXR, etc.)",
                    file_types=["image"],
                    type="filepath",
                )
                depth_scale = gr.Number(
                    label="Depth Scale (multiply raw values to get metres)",
                    value=1.0,
                    precision=6,
                )
            gr.Markdown(
                "_Set scale to **0.001** if your depth is in **millimetres**, "
                "or **1.0** if already in metres. Leave empty to use MoGe._"
            )
            gr.Markdown("**Camera Intrinsics** _(leave all blank to use MoGe prediction)_")
            with gr.Row():
                fx_in = gr.Number(label="fx", value=None, precision=4)
                fy_in = gr.Number(label="fy", value=None, precision=4)
                cx_in = gr.Number(label="cx", value=None, precision=4)
                cy_in = gr.Number(label="cy", value=None, precision=4)

        with gr.Row():
            point_mode = gr.Radio(
                choices=["Positive (include)", "Negative (exclude)"],
                value="Positive (include)",
                label="Point Type",
                interactive=True,
            )
            undo_btn = gr.Button("Undo Last Point", variant="secondary")
            clear_btn = gr.Button("Clear All Points", variant="secondary")

        with gr.Row():
            confirm_btn = gr.Button(
                "Confirm & Estimate Pose",
                variant="primary",
                interactive=False,
                visible=True,
            )

        with gr.Row():
            with gr.Column(scale=3):
                depth_viz_image = gr.Image(
                    label="Depth (viridis)",
                    type="numpy",
                    interactive=False,
                    height=400,
                )
            with gr.Column(scale=3):
                plot_3d = gr.Plot(label="3D View (Point Cloud & Bbox)")

        status_box = gr.Textbox(label="Status", lines=5, interactive=False)
        session_state = gr.State(value=None)

        input_image.upload(
            fn=on_image_upload,
            inputs=[input_image],
            outputs=[input_image, output_image, status_box, confirm_btn, depth_viz_image, plot_3d, session_state],
        )
        input_image.select(
            fn=on_image_click,
            inputs=[input_image, point_mode, session_state],
            outputs=[output_image, status_box, confirm_btn, session_state],
        )
        undo_btn.click(
            fn=on_undo_point,
            inputs=[session_state],
            outputs=[output_image, status_box, confirm_btn, session_state],
        )
        clear_btn.click(
            fn=on_clear_points,
            inputs=[session_state],
            outputs=[output_image, status_box, confirm_btn, session_state],
        )
        confirm_btn.click(
            fn=on_confirm_pose,
            inputs=[depth_file, depth_scale, fx_in, fy_in, cx_in, cy_in, session_state],
            outputs=[output_image, depth_viz_image, plot_3d, status_box, session_state],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="6D Pose Estimation Gradio App (UniPose9D)")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT), help="Path to UniPose9D checkpoint.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml (default: next to checkpoint).")
    parser.add_argument(
        "--sam2-model-id",
        type=str,
        default=DEFAULT_SAM2_MODEL_ID,
        help="SAM2 Hugging Face model id (checkpoint resolved under project checkpoints/).",
    )
    parser.add_argument("--moge-model", type=str, default=DEFAULT_MOGE_MODEL, help="MoGe Hugging Face repo id or path.")
    parser.add_argument("--scene-scale", type=float, default=1.0, help="Multiply MoGe depth by this factor.")
    parser.add_argument(
        "--scale-clustering",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="DBSCAN on predicted scales before aggregation (default: enabled). Use --no-scale-clustering to disable.",
    )
    parser.add_argument("--port", type=int, default=7860, help="Gradio server port.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link.")
    args = parser.parse_args()

    checkpoint_path = resolve_checkpoint(args.checkpoint)
    config_path = resolve_config_path(checkpoint_path, args.config)

    load_models(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        sam2_model_id=args.sam2_model_id,
        moge_model_name=args.moge_model,
        scene_scale=args.scene_scale,
        scale_clustering=args.scale_clustering,
    )

    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
