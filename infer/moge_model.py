from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from itertools import repeat
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.optimize import least_squares
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY_ROOT = ROOT / "third_party"
HF_CACHE_DIR = ROOT / ".cache" / "huggingface"
if str(THIRD_PARTY_ROOT) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_ROOT))

from dinov2.hub import backbones as dinov2_backbones  # noqa: E402


def normalized_view_plane_uv(width: int, height: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    aspect_ratio = width / height
    span_x = aspect_ratio / np.sqrt(1.0 + aspect_ratio**2)
    span_y = 1.0 / np.sqrt(1.0 + aspect_ratio**2)
    u = torch.linspace(-span_x * (width - 1) / width, span_x * (width - 1) / width, width, dtype=dtype, device=device)
    v = torch.linspace(-span_y * (height - 1) / height, span_y * (height - 1) / height, height, dtype=dtype, device=device)
    u, v = torch.meshgrid(u, v, indexing="xy")
    return torch.stack([u, v], dim=-1)


def solve_optimal_focal_shift(uv: np.ndarray, xyz: np.ndarray) -> tuple[float, float]:
    uv = uv.reshape(-1, 2).astype(np.float64, copy=False)
    xyz = xyz.reshape(-1, 3).astype(np.float64, copy=False)
    xy = xyz[:, :2]
    z = xyz[:, 2]

    def residual(shift: np.ndarray) -> np.ndarray:
        xy_proj = xy / (z + shift[0])[:, None]
        focal = (xy_proj * uv).sum() / np.square(xy_proj).sum()
        return (focal * xy_proj - uv).ravel()

    solution = least_squares(residual, x0=np.array([0.0], dtype=np.float64), ftol=1e-3, method="lm")
    optimal_shift = float(solution.x[0])
    xy_proj = xy / (z + optimal_shift)[:, None]
    optimal_focal = float((xy_proj * uv).sum() / np.square(xy_proj).sum())
    return optimal_shift, optimal_focal


def solve_optimal_shift(uv: np.ndarray, xyz: np.ndarray, focal: float) -> float:
    uv = uv.reshape(-1, 2).astype(np.float64, copy=False)
    xyz = xyz.reshape(-1, 3).astype(np.float64, copy=False)
    xy = xyz[:, :2]
    z = xyz[:, 2]

    def residual(shift: np.ndarray) -> np.ndarray:
        xy_proj = xy / (z + shift[0])[:, None]
        return (focal * xy_proj - uv).ravel()

    solution = least_squares(residual, x0=np.array([0.0], dtype=np.float64), ftol=1e-3, method="lm")
    return float(solution.x[0])


def recover_focal_shift(
    points: torch.Tensor,
    mask: torch.Tensor | None = None,
    focal: torch.Tensor | None = None,
    downsample_size: tuple[int, int] = (64, 64),
) -> tuple[torch.Tensor, torch.Tensor]:
    if points.dim() == 3:
        points = points.unsqueeze(0)
        if mask is not None:
            mask = mask.unsqueeze(0)
        if focal is not None and focal.dim() == 0:
            focal = focal.unsqueeze(0)
        squeeze_out = True
    elif points.dim() == 4:
        squeeze_out = False
    else:
        raise ValueError(f"Expected points with shape (H, W, 3) or (B, H, W, 3), got {tuple(points.shape)}.")

    height, width = points.shape[-3:-1]
    uv = normalized_view_plane_uv(width, height, dtype=points.dtype, device=points.device)
    points_lr = F.interpolate(points.permute(0, 3, 1, 2), downsample_size, mode="nearest").permute(0, 2, 3, 1)
    uv_lr = F.interpolate(uv.unsqueeze(0).permute(0, 3, 1, 2), downsample_size, mode="nearest").squeeze(0).permute(1, 2, 0)

    if mask is not None:
        mask_lr = F.interpolate(mask.float().unsqueeze(1), downsample_size, mode="nearest").squeeze(1) > 0
        mask_lr_np = mask_lr.cpu().numpy()
    else:
        mask_lr_np = None

    uv_lr_np = uv_lr.cpu().numpy()
    points_lr_np = points_lr.detach().cpu().numpy()
    focal_np = None if focal is None else focal.detach().cpu().numpy().reshape(-1)

    shifts: list[float] = []
    focals: list[float] = []
    for batch_idx in range(points.shape[0]):
        if mask_lr_np is None:
            points_i = points_lr_np[batch_idx].reshape(-1, 3)
            uv_i = uv_lr_np.reshape(-1, 2)
        else:
            valid = mask_lr_np[batch_idx]
            points_i = points_lr_np[batch_idx][valid]
            uv_i = uv_lr_np[valid]

        if len(uv_i) < 2:
            raise ValueError("MoGe produced too few valid points to recover focal length and shift.")

        if focal_np is None:
            shift_i, focal_i = solve_optimal_focal_shift(uv_i, points_i)
            shifts.append(shift_i)
            focals.append(focal_i)
        else:
            shifts.append(solve_optimal_shift(uv_i, points_i, float(focal_np[batch_idx])))

    shift_tensor = torch.tensor(shifts, dtype=points.dtype, device=points.device)
    if focal_np is None:
        focal_tensor = torch.tensor(focals, dtype=points.dtype, device=points.device)
    else:
        focal_tensor = focal.to(dtype=points.dtype, device=points.device)

    if squeeze_out:
        return focal_tensor[0], shift_tensor[0]
    return focal_tensor, shift_tensor


def normalized_intrinsics_from_focal(fx: torch.Tensor, fy: torch.Tensor) -> torch.Tensor:
    zeros = torch.zeros_like(fx)
    ones = torch.ones_like(fx)
    half = torch.full_like(fx, 0.5)
    row0 = torch.stack([fx, zeros, half], dim=-1)
    row1 = torch.stack([zeros, fy, half], dim=-1)
    row2 = torch.stack([zeros, zeros, ones], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


class ResidualConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        hidden_channels: int | None = None,
        kernel_size: int = 3,
        padding_mode: str = "replicate",
        activation: str = "relu",
        in_norm: str = "layer_norm",
        hidden_norm: str = "group_norm",
    ):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        hidden_channels = in_channels if hidden_channels is None else hidden_channels

        activation_layers = {
            "relu": nn.ReLU,
            "leaky_relu": lambda: nn.LeakyReLU(negative_slope=0.2),
            "silu": nn.SiLU,
            "elu": nn.ELU,
        }
        activation_layer = activation_layers[activation]

        input_norm = {
            "group_norm": nn.GroupNorm(in_channels // 32, in_channels),
            "layer_norm": nn.GroupNorm(1, in_channels),
            "instance_norm": nn.InstanceNorm2d(in_channels),
            "none": nn.Identity(),
        }[in_norm]
        hidden_norm_layer = {
            "group_norm": nn.GroupNorm(hidden_channels // 32, hidden_channels),
            "layer_norm": nn.GroupNorm(1, hidden_channels),
            "instance_norm": nn.InstanceNorm2d(hidden_channels),
            "none": nn.Identity(),
        }[hidden_norm]

        self.layers = nn.Sequential(
            input_norm,
            activation_layer(),
            nn.Conv2d(in_channels, hidden_channels, kernel_size=kernel_size, padding=kernel_size // 2, padding_mode=padding_mode),
            hidden_norm_layer,
            activation_layer(),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2, padding_mode=padding_mode),
        )
        self.skip_connection = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x) + self.skip_connection(x)


class DINOv2Encoder(nn.Module):
    def __init__(self, backbone: str, intermediate_layers: int | list[int], dim_out: int, **_: Any):
        super().__init__()
        self.intermediate_layers = intermediate_layers
        self.hub_loader = getattr(dinov2_backbones, backbone)
        self.backbone = self.hub_loader(pretrained=False)
        self.dim_features = self.backbone.blocks[0].attn.qkv.in_features
        num_features = intermediate_layers if isinstance(intermediate_layers, int) else len(intermediate_layers)
        self.output_projections = nn.ModuleList(
            [nn.Conv2d(self.dim_features, dim_out, kernel_size=1) for _ in range(num_features)]
        )
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(
        self,
        image: torch.Tensor,
        token_rows: int | torch.LongTensor,
        token_cols: int | torch.LongTensor,
        return_class_token: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        image_14 = F.interpolate(image, (token_rows * 14, token_cols * 14), mode="bilinear", align_corners=False, antialias=True)
        image_14 = (image_14 - self.image_mean) / self.image_std
        features = self.backbone.get_intermediate_layers(image_14, n=self.intermediate_layers, return_class_token=True)
        projected = torch.stack(
            [
                proj(feat.permute(0, 2, 1).unflatten(2, (token_rows, token_cols)).contiguous())
                for proj, (feat, _) in zip(self.output_projections, features)
            ],
            dim=1,
        ).sum(dim=1)
        if return_class_token:
            return projected, features[-1][1]
        return projected


class Resampler(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, type_: str, scale_factor: int = 2):
        if type_ == "pixel_shuffle":
            super().__init__(
                nn.Conv2d(in_channels, out_channels * (scale_factor**2), kernel_size=3, padding=1, padding_mode="replicate"),
                nn.PixelShuffle(scale_factor),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, padding_mode="replicate"),
            )
            for i in range(1, scale_factor**2):
                self[0].weight.data[i:: scale_factor**2] = self[0].weight.data[0:: scale_factor**2]
                self[0].bias.data[i:: scale_factor**2] = self[0].bias.data[0:: scale_factor**2]
        elif type_ in {"nearest", "bilinear"}:
            super().__init__(
                nn.Upsample(scale_factor=scale_factor, mode=type_, align_corners=False if type_ == "bilinear" else None),
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode="replicate"),
            )
        elif type_ == "conv_transpose":
            super().__init__(
                nn.ConvTranspose2d(in_channels, out_channels, kernel_size=scale_factor, stride=scale_factor),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, padding_mode="replicate"),
            )
            self[0].weight.data[:] = self[0].weight.data[:, :, :1, :1]
        elif type_ == "pixel_unshuffle":
            super().__init__(
                nn.PixelUnshuffle(scale_factor),
                nn.Conv2d(in_channels * (scale_factor**2), out_channels, kernel_size=3, padding=1, padding_mode="replicate"),
            )
        elif type_ == "avg_pool":
            super().__init__(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode="replicate"),
                nn.AvgPool2d(kernel_size=scale_factor, stride=scale_factor),
            )
        elif type_ == "max_pool":
            super().__init__(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode="replicate"),
                nn.MaxPool2d(kernel_size=scale_factor, stride=scale_factor),
            )
        else:
            raise ValueError(f"Unsupported resampler type: {type_}")


class MLP(nn.Sequential):
    def __init__(self, dims: Sequence[int]):
        layers: list[nn.Module] = []
        for dim_in, dim_out in zip(dims[:-2], dims[1:-1]):
            layers.extend([nn.Linear(dim_in, dim_out), nn.ReLU(inplace=True)])
        layers.append(nn.Linear(dims[-2], dims[-1]))
        super().__init__(*layers)


class ConvStack(nn.Module):
    def __init__(
        self,
        dim_in: int | None | Sequence[int | None],
        dim_res_blocks: Sequence[int],
        dim_out: int | None | Sequence[int | None],
        resamplers: str | Sequence[str],
        dim_times_res_block_hidden: int = 1,
        num_res_blocks: int | Sequence[int] = 1,
        res_block_in_norm: str = "layer_norm",
        res_block_hidden_norm: str = "group_norm",
        activation: str = "relu",
    ):
        super().__init__()
        self.input_blocks = nn.ModuleList(
            [
                nn.Conv2d(dim_in_i, dim_res_i, kernel_size=1) if dim_in_i is not None else nn.Identity()
                for dim_in_i, dim_res_i in zip(dim_in if isinstance(dim_in, Sequence) else repeat(dim_in), dim_res_blocks)
            ]
        )
        self.resamplers = nn.ModuleList(
            [
                Resampler(dim_prev, dim_next, resampler, scale_factor=2)
                for dim_prev, dim_next, resampler in zip(
                    dim_res_blocks[:-1],
                    dim_res_blocks[1:],
                    resamplers if isinstance(resamplers, Sequence) and not isinstance(resamplers, str) else [resamplers] * (len(dim_res_blocks) - 1),
                )
            ]
        )
        self.res_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    *[
                        ResidualConvBlock(
                            dim_res_i,
                            dim_res_i,
                            dim_times_res_block_hidden * dim_res_i,
                            activation=activation,
                            in_norm=res_block_in_norm,
                            hidden_norm=res_block_hidden_norm,
                        )
                        for _ in range(num_res_blocks[i] if isinstance(num_res_blocks, Sequence) else num_res_blocks)
                    ]
                )
                for i, dim_res_i in enumerate(dim_res_blocks)
            ]
        )
        self.output_blocks = nn.ModuleList(
            [
                nn.Conv2d(dim_res_i, dim_out_i, kernel_size=1) if dim_out_i is not None else nn.Identity()
                for dim_out_i, dim_res_i in zip(dim_out if isinstance(dim_out, Sequence) else repeat(dim_out), dim_res_blocks)
            ]
        )

    def forward(self, in_features: Sequence[torch.Tensor | None]) -> list[torch.Tensor | None]:
        out_features: list[torch.Tensor | None] = []
        for i, res_block in enumerate(self.res_blocks):
            feature = self.input_blocks[i](in_features[i])
            if i == 0:
                x = feature
            elif feature is not None:
                x = x + feature
            x = res_block(x)
            out_features.append(self.output_blocks[i](x))
            if i < len(self.res_blocks) - 1:
                x = self.resamplers[i](x)
        return out_features


class MoGeModel(nn.Module):
    def __init__(
        self,
        encoder: dict[str, Any],
        neck: dict[str, Any],
        points_head: dict[str, Any] | None = None,
        mask_head: dict[str, Any] | None = None,
        normal_head: dict[str, Any] | None = None,
        scale_head: dict[str, Any] | None = None,
        remap_output: str = "linear",
        num_tokens_range: Sequence[int] = (1200, 3600),
        **_: Any,
    ):
        super().__init__()

        self.remap_output = remap_output
        self.num_tokens_range = tuple(num_tokens_range)
        self.encoder = DINOv2Encoder(**encoder)
        self.neck = ConvStack(**neck)
        if points_head is not None:
            self.points_head = ConvStack(**points_head)
        if mask_head is not None:
            self.mask_head = ConvStack(**mask_head)
        if normal_head is not None:
            self.normal_head = ConvStack(**normal_head)
        if scale_head is not None:
            self.scale_head = MLP(**scale_head)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        model_kwargs: dict[str, Any] | None = None,
        **hf_kwargs: Any,
    ) -> "MoGeModel":
        checkpoint_path = Path(pretrained_model_name_or_path)
        if not checkpoint_path.exists():
            download_kwargs = dict(hf_kwargs)
            HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            download_kwargs.setdefault("cache_dir", str(HF_CACHE_DIR))
            checkpoint_path = Path(
                hf_hub_download(
                    repo_id=str(pretrained_model_name_or_path),
                    repo_type="model",
                    filename="model.pt",
                    **download_kwargs,
                )
            )

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model_config = dict(checkpoint["model_config"])
        if model_kwargs is not None:
            model_config.update(model_kwargs)
        model = cls(**model_config)
        model.load_state_dict(checkpoint["model"], strict=True)
        return model

    def _remap_points(self, points: torch.Tensor) -> torch.Tensor:
        if self.remap_output == "linear":
            return points
        if self.remap_output == "sinh":
            return torch.sinh(points)
        if self.remap_output == "exp":
            xy, z = points.split([2, 1], dim=-1)
            z = torch.exp(z)
            return torch.cat([xy * z, z], dim=-1)
        if self.remap_output == "sinh_exp":
            xy, z = points.split([2, 1], dim=-1)
            return torch.cat([torch.sinh(xy), torch.exp(z)], dim=-1)
        raise ValueError(f"Invalid remap output type: {self.remap_output}")

    def forward(self, image: torch.Tensor, num_tokens: int) -> dict[str, torch.Tensor]:
        batch_size, _, image_h, image_w = image.shape
        aspect_ratio = image_w / image_h
        base_h = int((num_tokens / aspect_ratio) ** 0.5)
        base_w = int((num_tokens * aspect_ratio) ** 0.5)

        features, cls_token = self.encoder(image, base_h, base_w, return_class_token=True)
        features = [features, None, None, None, None]

        for level in range(5):
            uv = normalized_view_plane_uv(
                width=base_w * (2**level),
                height=base_h * (2**level),
                dtype=image.dtype,
                device=image.device,
            )
            uv = uv.permute(2, 0, 1).unsqueeze(0).expand(batch_size, -1, -1, -1)
            if features[level] is None:
                features[level] = uv
            else:
                features[level] = torch.cat([features[level], uv], dim=1)

        features = self.neck(features)
        points = self.points_head(features)[-1] if hasattr(self, "points_head") else None
        mask = self.mask_head(features)[-1] if hasattr(self, "mask_head") else None
        normal = self.normal_head(features)[-1] if hasattr(self, "normal_head") else None
        metric_scale = self.scale_head(cls_token) if hasattr(self, "scale_head") else None

        if points is not None:
            points = F.interpolate(points, (image_h, image_w), mode="bilinear", align_corners=False, antialias=False)
            points = self._remap_points(points.permute(0, 2, 3, 1))
        if normal is not None:
            normal = F.interpolate(normal, (image_h, image_w), mode="bilinear", align_corners=False, antialias=False)
            normal = F.normalize(normal.permute(0, 2, 3, 1), dim=-1)
        if mask is not None:
            mask = F.interpolate(mask, (image_h, image_w), mode="bilinear", align_corners=False, antialias=False)
            mask = mask.squeeze(1).sigmoid()
        if metric_scale is not None:
            metric_scale = metric_scale.squeeze(1).exp()

        return {k: v for k, v in {"points": points, "normal": normal, "mask": mask, "metric_scale": metric_scale}.items() if v is not None}

    @torch.inference_mode()
    def infer(self, image: torch.Tensor, resolution_level: int = 9, num_tokens: int | None = None, use_fp16: bool = True) -> dict[str, torch.Tensor]:
        if image.dim() == 3:
            image = image.unsqueeze(0)
            squeeze_out = True
        elif image.dim() == 4:
            squeeze_out = False
        else:
            raise ValueError(f"Expected image with shape (3, H, W) or (B, 3, H, W), got {tuple(image.shape)}.")

        image = image.to(device=self.device, dtype=self.dtype)
        _, _, image_h, image_w = image.shape
        aspect_ratio = image_w / image_h

        if num_tokens is None:
            min_tokens, max_tokens = self.num_tokens_range
            num_tokens = int(min_tokens + (resolution_level / 9.0) * (max_tokens - min_tokens))

        autocast_context = (
            torch.autocast(device_type=self.device.type, dtype=torch.float16)
            if use_fp16 and self.device.type == "cuda" and self.dtype != torch.float16
            else nullcontext()
        )
        with autocast_context:
            output = self.forward(image, num_tokens=num_tokens)

        points = output.get("points")
        metric_scale = output.get("metric_scale")
        if points is None or metric_scale is None:
            raise RuntimeError("MoGe checkpoint must produce both points and metric scale.")

        points = points.float()
        mask = output.get("mask")
        mask_binary = mask.float() > 0.5 if mask is not None else None
        focal, shift = recover_focal_shift(points, mask_binary)

        scale_factor = torch.sqrt(torch.as_tensor(1.0 + aspect_ratio**2, device=points.device, dtype=points.dtype))
        fx = focal * scale_factor / (2.0 * aspect_ratio)
        fy = focal * scale_factor / 2.0
        intrinsics = normalized_intrinsics_from_focal(fx, fy)

        depth = points[..., 2] + shift[:, None, None]
        depth = depth * metric_scale[:, None, None].float()
        if mask_binary is not None:
            valid = mask_binary & (depth > 0)
            depth = torch.where(valid, depth, torch.zeros_like(depth))
        else:
            depth = torch.where(depth > 0, depth, torch.zeros_like(depth))

        outputs = {"depth": depth, "intrinsics": intrinsics}
        if mask_binary is not None:
            outputs["mask"] = mask_binary

        if squeeze_out:
            return {key: value.squeeze(0) for key, value in outputs.items()}
        return outputs


def load_moge_model(model_name_or_path: str, device: torch.device) -> MoGeModel:
    model = MoGeModel.from_pretrained(model_name_or_path).to(device)
    model.eval()
    return model


@torch.inference_mode()
def predict_depth_intrinsics(model: MoGeModel, rgb_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got {rgb_image.shape}.")

    tensor = torch.from_numpy(rgb_image).to(device=model.device, dtype=torch.float32).permute(2, 0, 1) / 255.0
    output = model.infer(tensor, use_fp16=model.device.type == "cuda")
    depth = output["depth"].detach().cpu().numpy().astype(np.float32)
    intrinsics = output["intrinsics"].detach().cpu().numpy().astype(np.float32)

    image_h, image_w = rgb_image.shape[:2]
    intrinsics[0, 0] *= image_w
    intrinsics[1, 1] *= image_h
    intrinsics[0, 2] *= image_w
    intrinsics[1, 2] *= image_h

    depth[~np.isfinite(depth)] = 0.0
    return depth, intrinsics
