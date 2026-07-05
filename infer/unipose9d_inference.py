from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from unipose9d_model import BeyondCPPF


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "last.ckpt"
DEFAULT_CONFIG = ROOT / "checkpoints" / "config.yaml"
DEFAULT_RGB = ROOT / "examples" / "desktop_scene" / "example.jpg"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "example"
DEFAULT_MOGE_MODEL = "Ruicheng/moge-2-vitl-normal"
DEFAULT_SAM2_MODEL_ID = "facebook/sam2.1-hiera-large"
DEFAULT_GROUNDING_MODEL = "IDEA-Research/grounding-dino-tiny"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: Path) -> dict:
    with config_path.open("r") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {config_path} did not parse to a dict.")
    return cfg


def resolve_config_path(checkpoint_path: Path, explicit_config: str | None) -> Path:
    if explicit_config is not None:
        return Path(explicit_config)
    if DEFAULT_CONFIG.exists():
        return DEFAULT_CONFIG
    candidate = checkpoint_path.parents[1] / ".hydra" / "config.yaml"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Could not find Hydra config for checkpoint {checkpoint_path}. "
        "Pass --config explicitly."
    )


def is_lfs_pointer(path: Path) -> bool:
    if not path.exists() or path.stat().st_size > 1024:
        return False
    try:
        return path.read_text(errors="ignore").startswith("version https://git-lfs.github.com/spec/v1")
    except OSError:
        return False


def resolve_checkpoint(checkpoint_arg: str) -> Path:
    checkpoint_path = Path(checkpoint_arg)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"UniPose9D checkpoint not found: {checkpoint_path}. "
            "The default checkpoint is stored with Git LFS; run `git lfs pull --include=checkpoints/last.ckpt` "
            "or pass --checkpoint /path/to/last.ckpt."
        )
    if is_lfs_pointer(checkpoint_path):
        raise RuntimeError(
            f"{checkpoint_path} is a Git LFS pointer, not the actual checkpoint. "
            "Run `git lfs install` once, then `git lfs pull --include=checkpoints/last.ckpt`."
        )
    return checkpoint_path


def load_pose_model(checkpoint_path: Path, config_path: Path, device: torch.device) -> tuple[BeyondCPPF, dict]:
    cfg = load_config(config_path)
    model = BeyondCPPF(cfg, pretrained_backbone=False)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model, cfg


def get_bbox(bbox, img_height: int, img_width: int):
    y1, x1, y2, x2 = bbox
    window_size = (max(y2 - y1, x2 - x1) // 40 + 1) * 40
    window_size = min(window_size, img_height - 40, img_width - 40)
    center = [(y1 + y2) // 2, (x1 + x2) // 2]
    rmin = center[0] - int(window_size / 2)
    rmax = center[0] + int(window_size / 2)
    cmin = center[1] - int(window_size / 2)
    cmax = center[1] + int(window_size / 2)
    if rmin < 0:
        delta = -rmin
        rmin = 0
        rmax += delta
    if cmin < 0:
        delta = -cmin
        cmin = 0
        cmax += delta
    if rmax > img_height:
        delta = rmax - img_height
        rmax = img_height
        rmin -= delta
    if cmax > img_width:
        delta = cmax - img_width
        cmax = img_width
        cmin -= delta
    return rmin, rmax, cmin, cmax


def get_dir(src_point, rot_rad):
    sn, cs = np.sin(rot_rad), np.cos(rot_rad)
    return [src_point[0] * cs - src_point[1] * sn, src_point[0] * sn + src_point[1] * cs]


def get_3rd_point(a, b):
    direct = a - b
    return b + np.array([-direct[1], direct[0]], dtype=np.float32)


def get_affine_transform(center, scale, rot, output_size):
    if isinstance(center, (tuple, list)):
        center = np.array(center, dtype=np.float32)
    if isinstance(scale, (int, float)):
        scale = np.array([scale, scale], dtype=np.float32)
    if isinstance(output_size, (int, float)):
        output_size = (output_size, output_size)

    src_w = scale[0]
    dst_w, dst_h = output_size
    rot_rad = np.pi * rot / 180
    src_dir = get_dir([0, src_w * -0.5], rot_rad)
    dst_dir = np.array([0, dst_w * -0.5], np.float32)

    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src[0, :] = center
    src[1, :] = center + src_dir
    dst[0, :] = [dst_w * 0.5, dst_h * 0.5]
    dst[1, :] = np.array([dst_w * 0.5, dst_h * 0.5], np.float32) + dst_dir
    src[2:, :] = get_3rd_point(src[0, :], src[1, :])
    dst[2:, :] = get_3rd_point(dst[0, :], dst[1, :])
    return cv2.getAffineTransform(np.float32(src), np.float32(dst))


def crop_resize_by_warp_affine(img, center, scale, output_size, interpolation=cv2.INTER_LINEAR):
    if isinstance(scale, (int, float)):
        scale = (scale, scale)
    if isinstance(output_size, int):
        output_size = (output_size, output_size)
    trans = get_affine_transform(center, scale, 0, output_size)
    return cv2.warpAffine(img, trans, (int(output_size[0]), int(output_size[1])), flags=interpolation)


def get_2d_coord_np(width: int, height: int):
    x = np.linspace(0, width - 1, width, dtype=np.float32)
    y = np.linspace(0, height - 1, height, dtype=np.float32)
    return np.asarray(np.meshgrid(x, y))


def aug_bbox_eval(bbox_xyxy, im_h, im_w):
    x1, y1, x2, y2 = bbox_xyxy.copy()
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bbox_center = np.array([cx, cy])
    scale = max(y2 - y1, x2 - x1)
    scale = min(scale, max(im_h, im_w)) * 1.0
    return bbox_center, scale


def depth_to_pcl(depth: np.ndarray, intrinsics: np.ndarray, xymap: np.ndarray, valid: np.ndarray) -> np.ndarray:
    flat_intrinsics = intrinsics.reshape(-1)
    cx, cy, fx, fy = flat_intrinsics[2], flat_intrinsics[5], flat_intrinsics[0], flat_intrinsics[4]
    if fx == 0 or fy == 0:
        raise ValueError(f"Invalid intrinsics: fx={fx}, fy={fy}")
    depth_flat = depth.reshape(-1).astype(np.float32)[valid]
    x_map = xymap[0].reshape(-1)[valid]
    y_map = xymap[1].reshape(-1)[valid]
    real_x = (x_map - cx) * depth_flat / fx
    real_y = (y_map - cy) * depth_flat / fy
    return np.stack((real_x, real_y, depth_flat), axis=-1).astype(np.float32)


def sample_points(pcl: np.ndarray, n_pts: int) -> tuple[np.ndarray, np.ndarray]:
    total = pcl.shape[0]
    if total < n_pts:
        pcl_out = np.concatenate([np.tile(pcl, (n_pts // total, 1)), pcl[: n_pts % total]], axis=0)
        ids = np.concatenate([np.tile(np.arange(total), n_pts // total), np.arange(n_pts % total)], axis=0)
    else:
        ids = np.random.permutation(total)[:n_pts]
        pcl_out = pcl[ids]
    return ids, pcl_out


def dbscan_scale_mean(scales: torch.Tensor, eps_ratio: float = 0.05, min_samples: int = 3) -> torch.Tensor:
    if scales.numel() == 0:
        raise ValueError("Cannot cluster empty scale predictions.")
    if scales.ndim == 1:
        return scales
    if len(scales) < min_samples:
        return torch.mean(scales, dim=0)
    from sklearn.cluster import DBSCAN

    eps = float(eps_ratio * torch.mean(scales, dim=0).max().item())
    if eps < 1e-8:
        return torch.mean(scales, dim=0)
    labels = torch.from_numpy(DBSCAN(eps=eps, min_samples=min_samples).fit(scales.detach().cpu().numpy()).labels_)
    if torch.any(labels >= 0):
        bins = torch.bincount(labels[labels >= 0])
        best_label = torch.argmax(bins).item()
        return torch.mean(scales[labels.to(scales.device) == best_label], dim=0)
    return torch.mean(scales, dim=0)


def umeyama_algorithm(X, Y, estimate_scale=False, allow_reflection=False, eps=1e-9):
    if X.dim() == 2:
        X, Y = X.unsqueeze(0), Y.unsqueeze(0)
        squeeze_out = True
    else:
        squeeze_out = False
    batch_size, num_points, dim = X.shape
    X = X.to(dtype=torch.float64)
    Y = Y.to(dtype=torch.float64)
    mu_x = X.mean(1, keepdim=True)
    mu_y = Y.mean(1, keepdim=True)
    Xc = X - mu_x
    Yc = Y - mu_y
    sigma = torch.matmul(Yc.transpose(1, 2), Xc) / num_points
    U, S, Vh = torch.linalg.svd(sigma, full_matrices=True)
    V = Vh.transpose(-2, -1)
    det_uv = torch.det(torch.matmul(U, V.transpose(-2, -1)))
    D = torch.eye(dim, dtype=torch.float64, device=X.device).expand(batch_size, dim, dim).clone()
    if not allow_reflection:
        D[:, -1, -1] = det_uv.sign()
    R = U @ D @ V.transpose(-2, -1)
    var_x = (Xc.square().sum(dim=[1, 2]) / num_points).clamp_min(eps)
    if estimate_scale:
        s = (S * D.diagonal(dim1=-2, dim2=-1)).sum(dim=-1) / var_x
    else:
        s = torch.ones(batch_size, dtype=torch.float64, device=X.device)
    R_mu_x = torch.matmul(R, mu_x.squeeze(1).unsqueeze(-1)).squeeze(-1)
    t = mu_y.squeeze(1) - s.unsqueeze(-1) * R_mu_x
    if squeeze_out:
        return R[0].float(), t[0].float(), s[0].float()
    return R.float(), t.float(), s.float()


def ransac_umeyama_parallel(source_points, target_points, max_iterations=1024, threshold=0.01, min_inliers=10):
    if source_points.shape != target_points.shape or source_points.shape[1] != 3:
        raise ValueError("source_points and target_points must both be shaped (N, 3).")
    num_points = source_points.shape[0]
    if num_points < min_inliers:
        raise ValueError(f"Not enough points for RANSAC: {num_points} < {min_inliers}.")

    all_indices = torch.randint(0, num_points, (max_iterations, min_inliers), device=source_points.device)
    src_subsets = source_points[all_indices]
    tgt_subsets = target_points[all_indices]
    R_all, t_all, s_all = umeyama_algorithm(src_subsets, tgt_subsets, estimate_scale=False)
    transformed = torch.matmul(source_points.unsqueeze(0), R_all.transpose(1, 2)) + t_all[:, None, :]
    dists = torch.norm(transformed - target_points.unsqueeze(0), dim=2)
    inlier_mask = dists < threshold
    inlier_counts = inlier_mask.sum(dim=1)
    best_idx = torch.argmax(inlier_counts)
    best_inliers = torch.where(inlier_mask[best_idx])[0]
    best_R, best_t = R_all[best_idx], t_all[best_idx]
    if best_inliers.numel() >= min_inliers:
        best_R, best_t, _ = umeyama_algorithm(source_points[best_inliers], target_points[best_inliers], estimate_scale=False)
    return best_R, best_t, best_inliers, int(best_inliers.numel())


def get_3d_bbox(scale, shift=0):
    bbox_3d = np.array(
        [
            [scale[0] / 2, +scale[1] / 2, scale[2] / 2],
            [scale[0] / 2, +scale[1] / 2, -scale[2] / 2],
            [-scale[0] / 2, +scale[1] / 2, scale[2] / 2],
            [-scale[0] / 2, +scale[1] / 2, -scale[2] / 2],
            [+scale[0] / 2, -scale[1] / 2, scale[2] / 2],
            [+scale[0] / 2, -scale[1] / 2, -scale[2] / 2],
            [-scale[0] / 2, -scale[1] / 2, scale[2] / 2],
            [-scale[0] / 2, -scale[1] / 2, -scale[2] / 2],
        ]
    ) + shift
    return bbox_3d.transpose()


def transform_coordinates_3d(coordinates, RT):
    coordinates = np.vstack([coordinates, np.ones((1, coordinates.shape[1]), dtype=np.float32)])
    transformed = RT @ coordinates
    return transformed[:3, :] / transformed[3, :]


def calculate_2d_projections(coordinates_3d, intrinsics):
    projected = intrinsics @ coordinates_3d
    projected = projected[:2, :] / projected[2, :]
    return projected.transpose().astype(np.int32)


def draw_bbox_axes(img, imgpts, axes, color, size):
    imgpts = np.int32(imgpts).reshape(-1, 2)
    for i, j in zip([4, 5, 6, 7], [5, 7, 4, 6]):
        img = cv2.line(img, tuple(imgpts[i]), tuple(imgpts[j]), color, size)
    for i, j in zip(range(4), range(4, 8)):
        img = cv2.line(img, tuple(imgpts[i]), tuple(imgpts[j]), color, size)
    for i, j in zip([0, 1, 2, 3], [1, 3, 0, 2]):
        img = cv2.line(img, tuple(imgpts[i]), tuple(imgpts[j]), color, size)
    img = cv2.line(img, tuple(axes[0]), tuple(axes[1]), (0, 0, 255), size)
    img = cv2.line(img, tuple(axes[0]), tuple(axes[3]), (255, 0, 0), size)
    img = cv2.line(img, tuple(axes[0]), tuple(axes[2]), (0, 255, 0), size)
    return img


def draw_pose(img, intrinsics, rot, center, scale, color=(255, 255, 0)):
    mat = np.eye(4, dtype=np.float32)
    scale_norm = np.linalg.norm(scale)
    mat[:3, :3] = rot * scale_norm
    mat[:3, 3] = center
    xyz_axis = 0.3 * np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.float32).transpose()
    projected_axes = calculate_2d_projections(transform_coordinates_3d(xyz_axis, mat), intrinsics)
    projected_bbox = calculate_2d_projections(transform_coordinates_3d(get_3d_bbox(scale / scale_norm, 0), mat), intrinsics)
    tl_corner = projected_bbox.min(0)
    br_corner = projected_bbox.max(0)
    line_size = max(1, int((br_corner - tl_corner).max() // 45))
    return draw_bbox_axes(img, projected_bbox, projected_axes, color, line_size)


def load_depth(depth_path: Path, depth_scale: float) -> np.ndarray:
    if depth_path.suffix == ".npy":
        depth = np.load(depth_path)
    else:
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise FileNotFoundError(f"Could not read depth image {depth_path}.")
    return depth.astype(np.float32) * depth_scale


def parse_sam2_points(raw_points, image_shape) -> list[tuple[float, float, int]]:
    if raw_points is None:
        return []

    height, width = image_shape[:2]
    points: list[tuple[float, float, int]] = []
    for raw_point in raw_points:
        x, y, label_value = raw_point
        if label_value not in (0.0, 1.0):
            raise ValueError(f"SAM2 point labels must be 0 or 1, got {label_value}.")
        if not (0.0 <= x < width) or not (0.0 <= y < height):
            raise ValueError(f"SAM2 point ({x}, {y}) is outside image bounds {(width, height)}.")
        points.append((float(x), float(y), int(label_value)))
    return points


def resolve_mask(args, rgb: np.ndarray, device: torch.device) -> tuple[np.ndarray, dict]:
    point_prompts = parse_sam2_points(args.sam2_point, rgb.shape)
    num_sources = int(args.sam2_text is not None) + int(bool(point_prompts))
    if num_sources != 1:
        raise ValueError("Provide exactly one SAM2 prompt source: --sam2-text or one or more --sam2-point prompts.")

    if args.sam2_text is not None and not args.sam2_text.strip():
        raise ValueError("--sam2-text must not be empty.")

    from sam2_mask import (
        build_grounding_dino,
        build_sam2_predictor,
        predict_mask_from_points,
        predict_mask_from_text,
        resolve_sam2_checkpoint,
        resolve_sam2_config,
    )

    sam2_checkpoint, downloaded_sam2 = resolve_sam2_checkpoint(args.sam2_model_id)
    sam2_config = resolve_sam2_config(args.sam2_model_id)
    if downloaded_sam2:
        print(f"Downloaded SAM2 checkpoint to {sam2_checkpoint}.")

    predictor = build_sam2_predictor(
        sam2_checkpoint=sam2_checkpoint,
        sam2_config=sam2_config,
        device=device,
    )

    if args.sam2_text is not None:
        grounding_processor, grounding_model = build_grounding_dino(args.grounding_model, device)
        mask, mask_info = predict_mask_from_text(
            grounding_processor=grounding_processor,
            grounding_model=grounding_model,
            predictor=predictor,
            image_rgb=rgb,
            text_prompt=args.sam2_text,
            device=device,
            box_threshold=args.sam2_box_threshold,
            text_threshold=args.sam2_text_threshold,
        )
    else:
        point_coords = np.array([[x, y] for x, y, _ in point_prompts], dtype=np.float32)
        point_labels = np.array([label for _, _, label in point_prompts], dtype=np.int32)
        mask, mask_info = predict_mask_from_points(
            predictor=predictor,
            image_rgb=rgb,
            point_coords=point_coords,
            point_labels=point_labels,
        )
        mask_info["points"] = [[x, y, label] for x, y, label in point_prompts]

    if not mask.any():
        raise ValueError("Resolved mask is empty.")

    mask_info["sam2_model_id"] = args.sam2_model_id
    mask_info["sam2_checkpoint"] = str(sam2_checkpoint)
    mask_info["sam2_config"] = sam2_config
    mask_info["num_foreground_pixels"] = int(mask.sum())
    return mask, mask_info


def load_intrinsics(args) -> np.ndarray | None:
    if args.intrinsics is not None:
        intrinsics_path = Path(args.intrinsics)
        if intrinsics_path.suffix == ".npy":
            intrinsics = np.load(intrinsics_path)
        else:
            intrinsics = np.loadtxt(intrinsics_path)
        if intrinsics.shape != (3, 3):
            raise ValueError(f"Intrinsics at {intrinsics_path} must have shape (3, 3), got {intrinsics.shape}.")
        return intrinsics.astype(np.float32)

    values = [args.fx, args.fy, args.cx, args.cy]
    if all(v is None for v in values):
        return None
    if any(v is None for v in values):
        raise ValueError("Provide either --intrinsics, all of --fx --fy --cx --cy, or nothing so MoGe can estimate intrinsics.")
    return np.array([[args.fx, 0.0, args.cx], [0.0, args.fy, args.cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def resolve_depth_and_intrinsics(
    args,
    rgb: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, str, str]:
    depth = load_depth(Path(args.depth), args.depth_scale) if args.depth is not None else None
    intrinsics = load_intrinsics(args)
    depth_source = "input" if depth is not None else "moge"
    intrinsics_source = "input" if intrinsics is not None else "moge"

    if depth is None or intrinsics is None:
        from moge_model import load_moge_model, predict_depth_intrinsics

        missing = []
        if depth is None:
            missing.append("depth")
        if intrinsics is None:
            missing.append("intrinsics")
        print(f"Estimating {', '.join(missing)} with MoGe ({args.moge_model}).")

        moge_model = load_moge_model(args.moge_model, device)
        moge_depth, moge_intrinsics = predict_depth_intrinsics(moge_model, rgb)
        if depth is None:
            depth = moge_depth
        if intrinsics is None:
            intrinsics = moge_intrinsics

    return depth, intrinsics, depth_source, intrinsics_source


@torch.no_grad()
def estimate_pose(
    rgb: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    intrinsics: np.ndarray,
    model: BeyondCPPF,
    device: torch.device,
    image_size: int,
    num_points: int,
    num_tuples: int,
    num_steps: int,
    num_repeats: int,
    ransac_hops: int,
    ransac_iterations: int,
    scale_clustering: bool,
):
    im_h, im_w = rgb.shape[:2]
    ys, xs = np.argwhere(mask).transpose(1, 0)
    if len(ys) == 0:
        raise ValueError("Mask is empty.")

    rmin, rmax, cmin, cmax = np.min(ys), np.max(ys), np.min(xs), np.max(xs)
    rmin, rmax, cmin, cmax = get_bbox([rmin, cmin, rmax, cmax], im_h, im_w)
    bbox_xyxy = np.array([cmin, rmin, cmax, rmax])
    bbox_center, scale = aug_bbox_eval(bbox_xyxy, im_h, im_w)

    coord_2d = get_2d_coord_np(im_w, im_h).transpose(1, 2, 0)
    roi_coord_2d = crop_resize_by_warp_affine(coord_2d, bbox_center, scale, (image_size, image_size), interpolation=cv2.INTER_NEAREST).transpose(2, 0, 1)
    roi_rgb_raw = crop_resize_by_warp_affine(rgb, bbox_center, scale, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    roi_rgb = roi_rgb_raw.transpose(2, 0, 1) / 255.0
    roi_mask = crop_resize_by_warp_affine(mask.astype(np.float32), bbox_center, scale, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
    roi_depth = crop_resize_by_warp_affine(depth.astype(np.float32), bbox_center, scale, (image_size, image_size), interpolation=cv2.INTER_NEAREST)

    depth_valid = np.isfinite(roi_depth) & (roi_depth > 0)
    roi_valid = roi_mask.astype(bool) & depth_valid
    if np.sum(roi_valid) <= 1:
        raise ValueError("No valid masked depth pixels inside ROI.")

    valid_flat = roi_valid.reshape(-1)
    ys_roi, xs_roi = np.argwhere(roi_valid).transpose(1, 0)
    pcl_in = depth_to_pcl(roi_depth, intrinsics, roi_coord_2d, valid_flat)
    if len(pcl_in) < 50:
        raise ValueError(f"Point cloud too small after masking: {len(pcl_in)} points.")

    ids, pcl_in = sample_points(pcl_in, num_points)
    xs_roi, ys_roi = xs_roi[ids], ys_roi[ids]

    pcl_tensor = torch.from_numpy(pcl_in).float().to(device)
    median_center = torch.median(pcl_tensor, dim=0).values
    mad_per_axis = torch.median(torch.abs(pcl_tensor - median_center), dim=0).values
    obj_diameter = (4.0 * mad_per_axis).norm().item()
    initial_thr = max(0.01, min(0.05, 0.03 * obj_diameter))

    batch = {
        "roi_rgb": torch.from_numpy(roi_rgb).float().unsqueeze(0).to(device),
        "pts": torch.from_numpy(pcl_in).float().unsqueeze(0).to(device),
        "roi_xs": torch.from_numpy(xs_roi).float().unsqueeze(0).to(device),
        "roi_ys": torch.from_numpy(ys_roi).float().unsqueeze(0).to(device),
    }

    point_descs = model.extract_point_descs(batch)
    best_candidate = None

    tuple_width = model.num_more + 2
    for _ in range(num_repeats):
        point_idxs_all = torch.randint(0, len(pcl_in), (num_tuples, tuple_width), device=device)
        preds_coords, preds_scale, _, point_idxs_all = model.sample_joint(
            batch,
            point_descs=point_descs,
            point_idxs_all=point_idxs_all.unsqueeze(0),
            num_steps=num_steps,
        )

        preds_coords = preds_coords.reshape(-1, 6)
        preds_scale = preds_scale.reshape(-1, 3)

        input_points = torch.from_numpy(pcl_in).float().to(device)
        input_pairs = torch.stack([input_points[point_idxs_all[0, :, 0]], input_points[point_idxs_all[0, :, 1]]], dim=1)
        input_pairs_flat = input_pairs.reshape(-1, 3)
        pred_pairs = preds_coords.reshape(-1, 2, 3)
        scale_ratio = torch.norm(input_pairs[:, 1] - input_pairs[:, 0], dim=-1) / torch.maximum(
            torch.norm(pred_pairs[:, 1] - pred_pairs[:, 0], dim=-1),
            torch.tensor(1e-7, device=device),
        )
        pred_pairs_flat = (pred_pairs * scale_ratio[:, None, None]).reshape(-1, 3)

        best_R = None
        best_t = None
        best_mask = None
        best_num = -1
        thr = initial_thr
        for _ in range(ransac_hops):
            R_est, t_est, inlier_idx, num_inliers = ransac_umeyama_parallel(
                pred_pairs_flat,
                input_pairs_flat,
                max_iterations=ransac_iterations,
                threshold=thr,
                min_inliers=10,
            )
            mask_hop = torch.zeros(len(pred_pairs_flat) // 2, dtype=torch.bool, device=device)
            if inlier_idx.numel() > 0:
                mask_hop[inlier_idx // 2] = True
            if num_inliers > best_num:
                best_R = R_est
                best_t = t_est
                best_mask = mask_hop
                best_num = num_inliers
            if num_inliers > 0.1 * len(pred_pairs_flat):
                thr = 0.05 * torch.mean(preds_scale[mask_hop], dim=0).max().item()
            else:
                thr *= 1.5

        if best_mask is None:
            raise RuntimeError("RANSAC failed to produce an inlier mask.")

        pred_world = (best_R @ pred_pairs_flat[::2][best_mask].T).T + best_t
        gt_world = input_pairs_flat[::2][best_mask]
        mse = torch.mean(torch.sum((pred_world - gt_world) ** 2, dim=1)).item() if best_mask.any() else 1e6
        if scale_clustering and best_num > 0:
            pred_scale = dbscan_scale_mean(preds_scale[best_mask])
        else:
            pred_scale = torch.mean(preds_scale[best_mask], dim=0) if best_num > 0 else preds_scale[0]

        candidate = {
            "rotation": best_R.cpu().numpy(),
            "translation": best_t.cpu().numpy(),
            "predicted_scale": pred_scale.cpu().numpy(),
            "inlier_count": int(best_num),
            "inlier_ratio": float(best_num / max(1, len(best_mask) * 2)),
            "mse": mse,
            "roi_rgb": roi_rgb_raw,
        }
        if best_candidate is None or candidate["mse"] < best_candidate["mse"]:
            best_candidate = candidate

    return best_candidate


def save_visualization(out_path: Path, rgb: np.ndarray, result: dict, intrinsics: np.ndarray):
    overlay = draw_pose(rgb.copy(), intrinsics, result["rotation"], result["translation"], result["predicted_scale"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


def save_mask(out_path: Path, mask: np.ndarray):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), mask.astype(np.uint8) * 255)


def main():
    parser = argparse.ArgumentParser(
        description="Self-contained UniPose9D pose inference from RGB plus a SAM2 point/text prompt, with optional MoGe depth/intrinsics."
    )
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="Path to the UniPose9D checkpoint.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to the model config.yaml.")
    parser.add_argument("--rgb", default=str(DEFAULT_RGB), help="Path to the RGB image.")
    parser.add_argument("--depth", default=None, help="Optional path to the depth file (.npy or image).")
    parser.add_argument("--sam2-text", default=None, help="Text prompt for GroundingDINO + SAM2 mask generation.")
    parser.add_argument(
        "--sam2-point",
        nargs=3,
        action="append",
        type=float,
        metavar=("X", "Y", "LABEL"),
        default=None,
        help="SAM2 point prompt as X Y LABEL. Repeat for multiple points. LABEL must be 1 (foreground) or 0 (background).",
    )
    parser.add_argument(
        "--sam2-model-id",
        default=DEFAULT_SAM2_MODEL_ID,
        help="Official SAM2 Hugging Face model id used to infer the default config and checkpoint filename.",
    )
    parser.add_argument(
        "--grounding-model",
        default=DEFAULT_GROUNDING_MODEL,
        help="GroundingDINO model id used with --sam2-text.",
    )
    parser.add_argument(
        "--sam2-box-threshold",
        type=float,
        default=0.4,
        help="GroundingDINO box confidence threshold for --sam2-text.",
    )
    parser.add_argument(
        "--sam2-text-threshold",
        type=float,
        default=0.3,
        help="GroundingDINO text threshold for --sam2-text.",
    )
    parser.add_argument("--intrinsics", default=None, help="Optional path to a 3x3 intrinsics file (.npy or text).")
    parser.add_argument("--fx", type=float, default=None)
    parser.add_argument("--fy", type=float, default=None)
    parser.add_argument("--cx", type=float, default=None)
    parser.add_argument("--cy", type=float, default=None)
    parser.add_argument(
        "--depth-scale",
        type=float,
        default=1.0,
        help="Multiply raw --depth values by this factor to convert them to metres.",
    )
    parser.add_argument("--moge-model", default=DEFAULT_MOGE_MODEL, help="MoGe checkpoint path or Hugging Face repo id.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-points", type=int, default=1024)
    parser.add_argument("--num-tuples", type=int, default=1000)
    parser.add_argument("--num-steps", type=int, default=32)
    parser.add_argument("--num-repeats", type=int, default=10)
    parser.add_argument("--ransac-hops", type=int, default=2)
    parser.add_argument("--ransac-iterations", type=int, default=1000)
    parser.add_argument(
        "--scale-clustering",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="DBSCAN on predicted scales before aggregation (default: enabled). Use --no-scale-clustering to disable.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible pose estimates. If unset, each run varies.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    if args.seed is not None:
        set_seed(args.seed)

    checkpoint_path = resolve_checkpoint(args.checkpoint)
    config_path = resolve_config_path(checkpoint_path, args.config)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    rgb_bgr = cv2.imread(args.rgb)
    if rgb_bgr is None:
        raise FileNotFoundError(f"Could not read RGB image {args.rgb}.")
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    mask, mask_info = resolve_mask(args, rgb, device)
    depth, intrinsics, depth_source, intrinsics_source = resolve_depth_and_intrinsics(args, rgb, device)
    model, cfg = load_pose_model(checkpoint_path, config_path, device)
    image_size = int(cfg.get("image_size", 448))

    if depth.shape[:2] != rgb.shape[:2]:
        raise ValueError(f"Depth shape {depth.shape[:2]} does not match RGB shape {rgb.shape[:2]}.")
    if mask.shape[:2] != rgb.shape[:2]:
        raise ValueError(f"Mask shape {mask.shape[:2]} does not match RGB shape {rgb.shape[:2]}.")

    result = estimate_pose(
        rgb,
        depth,
        mask,
        intrinsics,
        model,
        device,
        image_size=image_size,
        num_points=args.num_points,
        num_tuples=args.num_tuples,
        num_steps=args.num_steps,
        num_repeats=args.num_repeats,
        ransac_hops=args.ransac_hops,
        ransac_iterations=args.ransac_iterations,
        scale_clustering=args.scale_clustering,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_json = output_dir / "result.json"
    overlay_path = output_dir / "overlay.png"
    resolved_mask_path = output_dir / "resolved_mask.png"
    moge_depth_path = output_dir / "moge_depth.npy"
    moge_intrinsics_path = output_dir / "moge_intrinsics.npy"
    save_mask(resolved_mask_path, mask)
    save_visualization(overlay_path, rgb, result, intrinsics)

    if depth_source == "moge":
        np.save(moge_depth_path, depth.astype(np.float32))
    if intrinsics_source == "moge":
        np.save(moge_intrinsics_path, intrinsics.astype(np.float32))

    serializable = {
        "rotation": result["rotation"].tolist(),
        "translation": result["translation"].tolist(),
        "predicted_scale": result["predicted_scale"].tolist(),
        "inlier_count": result["inlier_count"],
        "inlier_ratio": result["inlier_ratio"],
        "mse": result["mse"],
        "mask": mask_info,
        "depth_source": depth_source,
        "intrinsics_source": intrinsics_source,
        "parameters": {
            "num_points": args.num_points,
            "num_tuples": args.num_tuples,
            "num_steps": args.num_steps,
            "num_repeats": args.num_repeats,
            "ransac_hops": args.ransac_hops,
            "ransac_iterations": args.ransac_iterations,
            "scale_clustering": args.scale_clustering,
        },
    }
    with result_json.open("w") as f:
        json.dump(serializable, f, indent=2)

    print(json.dumps(serializable, indent=2))
    print(f"Saved overlay to {overlay_path}")
    print(f"Saved resolved mask to {resolved_mask_path}")
    print(f"Saved JSON result to {result_json}")
    if depth_source == "moge":
        print(f"Saved MoGe depth to {moge_depth_path}")
    if intrinsics_source == "moge":
        print(f"Saved MoGe intrinsics to {moge_intrinsics_path}")


if __name__ == "__main__":
    main()
