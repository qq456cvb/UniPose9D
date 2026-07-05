from __future__ import annotations

from itertools import combinations
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.transforms import functional as tvf


ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY_ROOT = ROOT / "third_party"
if str(THIRD_PARTY_ROOT) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_ROOT))

from dinov2.hub.backbones import (  # noqa: E402
    dinov2_vitb14,
    dinov2_vitb14_reg,
    dinov2_vitg14,
    dinov2_vitg14_reg,
    dinov2_vitl14,
    dinov2_vitl14_reg,
    dinov2_vits14,
    dinov2_vits14_reg,
)


def _build_dinov2_backbone(backbone_size: str, reg: bool, pretrained: bool) -> nn.Module:
    builders = {
        ("small", False): dinov2_vits14,
        ("small", True): dinov2_vits14_reg,
        ("base", False): dinov2_vitb14,
        ("base", True): dinov2_vitb14_reg,
        ("large", False): dinov2_vitl14,
        ("large", True): dinov2_vitl14_reg,
        ("giant", False): dinov2_vitg14,
        ("giant", True): dinov2_vitg14_reg,
    }
    return builders[(backbone_size, reg)](pretrained=pretrained)


def _batched_gather_last(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    batch_size, _, channels = points.shape
    num_queries, num_samples = idx.shape[1], idx.shape[2]
    points_expanded = points.unsqueeze(1).expand(batch_size, num_queries, -1, -1)
    idx_expanded = idx.unsqueeze(-1).expand(-1, -1, -1, channels)
    return torch.gather(points_expanded, 2, idx_expanded)


class QueryAndGroupPure(nn.Module):
    """Pure-PyTorch ball-query grouping (no CUDA extension required)."""

    def __init__(self, radius: float, nsample: int, use_xyz: bool = True):
        super().__init__()
        self.radius = radius
        self.nsample = nsample
        self.use_xyz = use_xyz

    def forward(self, xyz: torch.Tensor, new_xyz: torch.Tensor, features: torch.Tensor | None = None) -> torch.Tensor:
        B, N, _ = xyz.shape

        diff = new_xyz.unsqueeze(2) - xyz.unsqueeze(1)       # (B, M, N, 3)
        dist_sq = (diff * diff).sum(dim=-1)                   # (B, M, N)
        within = dist_sq < (self.radius * self.radius)

        sort_key = torch.where(within, torch.arange(N, device=xyz.device), N)
        sorted_keys, sorted_order = sort_key.sort(dim=-1, stable=True)
        idx = sorted_order[..., : self.nsample]
        sel_valid = sorted_keys[..., : self.nsample] < N
        idx = torch.where(sel_valid, idx, idx[..., :1].expand_as(idx))

        grouped_xyz = _batched_gather_last(xyz, idx)
        grouped_xyz = grouped_xyz - new_xyz.unsqueeze(2)
        grouped_xyz = grouped_xyz.permute(0, 3, 1, 2).contiguous()

        if features is None:
            if not self.use_xyz:
                raise ValueError("QueryAndGroupPure needs XYZ features when features=None.")
            return grouped_xyz

        grouped_features = _batched_gather_last(features.transpose(1, 2).contiguous(), idx)
        grouped_features = grouped_features.permute(0, 3, 1, 2).contiguous()
        if self.use_xyz:
            return torch.cat([grouped_xyz, grouped_features], dim=1)
        return grouped_features


class _LoRA_qkv(nn.Module):
    def __init__(
        self,
        qkv: nn.Module,
        linear_a_q: nn.Module,
        linear_b_q: nn.Module,
        linear_a_v: nn.Module,
        linear_b_v: nn.Module,
    ):
        super().__init__()
        self.qkv = qkv
        self.linear_a_q = linear_a_q
        self.linear_b_q = linear_b_q
        self.linear_a_v = linear_a_v
        self.linear_b_v = linear_b_v
        self.dim = qkv.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x)
        qkv[:, :, : self.dim] += self.linear_b_q(self.linear_a_q(x))
        qkv[:, :, -self.dim :] += self.linear_b_v(self.linear_a_v(x))
        return qkv


def interpolate_features(
    descriptors: torch.Tensor,
    pts: torch.Tensor,
    h: int,
    w: int,
    normalize: bool = True,
    patch_size: int = 14,
    stride: int = 14,
) -> torch.Tensor:
    last_coord_h = ((h - patch_size) // stride) * stride + (patch_size / 2)
    last_coord_w = ((w - patch_size) // stride) * stride + (patch_size / 2)
    ah = 2 / (last_coord_h - (patch_size / 2))
    aw = 2 / (last_coord_w - (patch_size / 2))
    bh = 1 - last_coord_h * 2 / (last_coord_h - (patch_size / 2))
    bw = 1 - last_coord_w * 2 / (last_coord_w - (patch_size / 2))

    a = torch.tensor([[aw, ah]], device=pts.device, dtype=torch.float32)
    b = torch.tensor([[bw, bh]], device=pts.device, dtype=torch.float32)
    keypoints = (a * pts.float() + b).unsqueeze(-3)
    interpolated = F.grid_sample(descriptors, keypoints, align_corners=True, padding_mode="border")
    interpolated = interpolated.squeeze(-2)
    return F.normalize(interpolated, dim=1) if normalize else interpolated


class FinetuneDINO(nn.Module):
    def __init__(self, r: int, backbone_size: str, reg: bool = False, pretrained_backbone: bool = False):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank must be positive, got {r}.")

        self.backbone_size = backbone_size
        self.embedding_dims = {
            "small": 384,
            "base": 768,
            "large": 1024,
            "giant": 1536,
        }
        self.embedding_dim = self.embedding_dims[self.backbone_size]

        dinov2 = _build_dinov2_backbone(backbone_size, reg=reg, pretrained=pretrained_backbone)
        for param in dinov2.parameters():
            param.requires_grad = False

        for blk in dinov2.blocks[-4:]:
            w_qkv_linear = blk.attn.qkv
            dim = w_qkv_linear.in_features
            blk.attn.qkv = _LoRA_qkv(
                w_qkv_linear,
                nn.Linear(dim, r, bias=False),
                nn.Linear(r, dim, bias=False),
                nn.Linear(dim, r, bias=False),
                nn.Linear(r, dim, bias=False),
            )

        self.dinov2 = dinov2
        self.downsample_factor = 8
        self.refine_conv = nn.Conv2d(self.embedding_dim, self.embedding_dim, kernel_size=3, stride=1, padding=1)
        self.patch_size = 14
        self.target_res = 256
        self.input_transform = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    @torch.no_grad()
    def get_feature(self, rgbs: torch.Tensor, pts: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        tgt_size = (int(rgbs.shape[-2] * self.target_res / rgbs.shape[-1]), self.target_res)
        if rgbs.shape[-2] > rgbs.shape[-1]:
            tgt_size = (self.target_res, int(rgbs.shape[-1] * self.target_res / rgbs.shape[-2]))

        patch_h, patch_w = tgt_size[0] // self.downsample_factor, tgt_size[1] // self.downsample_factor
        rgb_resized = tvf.resize(rgbs, (patch_h * self.patch_size, patch_w * self.patch_size))

        resize_factor = [
            (patch_w * self.patch_size) / rgbs.shape[-1],
            (patch_h * self.patch_size) / rgbs.shape[-2],
        ]
        pts = pts * torch.tensor(resize_factor, device=pts.device, dtype=torch.float32)

        result = self.dinov2.forward_features(self.input_transform(rgb_resized))
        feature = result["x_norm_patchtokens"].reshape(rgb_resized.shape[0], patch_h, patch_w, -1).permute(0, 3, 1, 2)
        feature = self.refine_conv(feature)
        feature = interpolate_features(feature, pts, h=patch_h * self.patch_size, w=patch_w * self.patch_size, normalize=False)
        feature = feature.permute(0, 2, 1)
        return F.normalize(feature, p=2, dim=-1) if normalize else feature


class ResLayer(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.fc1 = nn.Linear(dim_in, dim_out)
        self.fc2 = nn.Linear(dim_out, dim_out)
        self.fc0 = nn.Linear(dim_in, dim_out) if dim_in != dim_out else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.fc0 is None else self.fc0(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x + residual


class DINOv2FeatureExtractor(nn.Module):
    def __init__(self, backbone_size: str, pretrained_backbone: bool = False):
        super().__init__()
        self.dinov2 = FinetuneDINO(r=4, backbone_size=backbone_size, pretrained_backbone=pretrained_backbone).eval()
        self.feature_dim = self.dinov2.embedding_dim
        for param in self.dinov2.parameters():
            param.requires_grad = False

    def forward(self, rgb_images: torch.Tensor, point_coords_2d: torch.Tensor) -> torch.Tensor:
        return self.dinov2.get_feature(rgb_images, point_coords_2d, normalize=True)


class PointNetWithRadius(nn.Module):
    def __init__(self, input_dim: int = 3, output_dim: int = 128, radii: list[float] | None = None):
        super().__init__()
        if radii is None:
            radii = [0.02, 0.04, 0.08]

        hidden_dim = 128
        self.radius_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    ResLayer(input_dim, hidden_dim),
                    ResLayer(hidden_dim, hidden_dim),
                    ResLayer(hidden_dim, hidden_dim),
                )
                for _ in radii
            ]
        )
        concat_dim = hidden_dim * len(radii)
        self.final_mlp = nn.Sequential(
            ResLayer(concat_dim, hidden_dim * 2),
            ResLayer(hidden_dim * 2, hidden_dim * 2),
            ResLayer(hidden_dim * 2, output_dim),
        )
        self.groupers = nn.ModuleList([QueryAndGroupPure(radius, 32 * (i + 1), use_xyz=True) for i, radius in enumerate(radii)])

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        radius_features = []
        for mlp, grouper in zip(self.radius_mlps, self.groupers):
            group_features = grouper(points, points)
            radius_features.append(mlp(group_features.permute(0, 2, 3, 1)).max(dim=2)[0])
        return self.final_mlp(torch.cat(radius_features, dim=-1))


def sinosoidal_positional_encoding(position: torch.Tensor, embedding_dim: int, max_positions: int = 10000) -> torch.Tensor:
    half_dim = embedding_dim // 2
    scale = math.log(max_positions) / (half_dim - 1)
    scale = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=position.device) * -scale)
    emb = position.float()[:, None] * scale[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1), mode="constant")
    return emb


class BeyondCPPF(nn.Module):
    def __init__(self, cfg: dict[str, Any], pretrained_backbone: bool = False):
        super().__init__()
        self.cfg = cfg
        self.dim_embed = int(cfg["dim_embed"])
        self.num_more = int(cfg["num_more"])
        self.num_tuples = int(cfg["num_tuples"])
        self.joint_dim = 9

        self.dinov2_extractor = DINOv2FeatureExtractor(cfg["dinov2_backbone_size"], pretrained_backbone=pretrained_backbone)
        self.pointnet = PointNetWithRadius(input_dim=3, output_dim=self.dim_embed)

        dinov2_dim = self.dinov2_extractor.feature_dim
        transformer_dim = self.dim_embed
        self.dinov2_transform = nn.Linear(dinov2_dim, transformer_dim)
        self.pointnet_transform = nn.Linear(self.dim_embed, transformer_dim)

        combined_desc_dim = transformer_dim * 2
        coord_dim = len(list(combinations(range(self.num_more + 2), 2))) * 3
        input_dim = coord_dim + transformer_dim

        layers = [input_dim, self.dim_embed, self.dim_embed, self.dim_embed, self.dim_embed, self.dim_embed]
        self.tuple_encoder = nn.Sequential(*[ResLayer(layers[i], layers[i + 1]) for i in range(len(layers) - 1)])

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.dim_embed,
            nhead=8,
            dim_feedforward=self.dim_embed * 4,
            batch_first=True,
            norm_first=True,
        )
        self.tuple_transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        num_g = int(cfg["gm"]["num_g"])
        self.gm_encoder = nn.Sequential(
            ResLayer(self.dim_embed + self.dim_embed + self.joint_dim, self.dim_embed),
            ResLayer(self.dim_embed, self.dim_embed),
            ResLayer(self.dim_embed, num_g * (self.joint_dim + 1)),
        )
        self.logstd_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.dim_embed, self.dim_embed),
            nn.SiLU(),
            nn.Linear(self.dim_embed, self.dim_embed),
            nn.SiLU(),
            nn.Linear(self.dim_embed, 1),
        )
        self.diffusion_time_embed = nn.Sequential(
            nn.Linear(self.dim_embed, self.dim_embed),
            nn.ReLU(),
            nn.Linear(self.dim_embed, self.dim_embed),
        )
        self.desc_pair_transform = nn.Linear(combined_desc_dim * (self.num_more + 2), transformer_dim)

    def normalize_scale(self, scale: torch.Tensor) -> torch.Tensor:
        return torch.log(scale)

    def denormalize_scale(self, log_scale: torch.Tensor) -> torch.Tensor:
        return torch.exp(log_scale)

    def denormalize_nocs(self, nocs: torch.Tensor) -> torch.Tensor:
        return nocs / 2.0

    def prepare_tuple_inputs(self, points: torch.Tensor, point_descs: torch.Tensor, point_idxs_all: torch.Tensor) -> torch.Tensor:
        batch_size = points.shape[0]
        num_tuples = point_idxs_all.shape[1]
        batch_idx = torch.arange(batch_size, device=points.device).unsqueeze(1).expand(-1, num_tuples)

        coord_diffs = []
        for i, j in combinations(range(point_idxs_all.shape[-1]), 2):
            points_i = points[batch_idx, point_idxs_all[:, :, i]]
            points_j = points[batch_idx, point_idxs_all[:, :, j]]
            coord_diffs.append(points_i - points_j)
        coord_inputs = torch.cat(coord_diffs, dim=-1)

        desc_list = []
        for i in range(self.num_more + 2):
            desc_list.append(point_descs[batch_idx, point_idxs_all[:, :, i]])
        desc_inputs = torch.cat(desc_list, dim=-1)
        aggregated_desc = self.desc_pair_transform(desc_inputs)
        return torch.cat([coord_inputs, aggregated_desc], dim=-1)

    @torch.no_grad()
    def extract_point_descs(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        points = batch["pts"]
        rgb_roi = batch["roi_rgb"]
        point_coords_2d = torch.stack([batch["roi_xs"].float(), batch["roi_ys"].float()], dim=-1)

        dinov2_features = self.dinov2_extractor(rgb_roi, point_coords_2d)
        pointnet_features = self.pointnet(points)
        dinov2_proj = self.dinov2_transform(dinov2_features)
        pointnet_proj = self.pointnet_transform(pointnet_features)
        return torch.cat([dinov2_proj, pointnet_proj], dim=-1)

    @torch.no_grad()
    def extract_tuple_features(
        self,
        batch: dict[str, torch.Tensor],
        num_tuples: int | None = None,
        point_descs: torch.Tensor | None = None,
        point_idxs_all: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        points = batch["pts"]
        if point_descs is None:
            point_descs = self.extract_point_descs(batch)

        batch_size, num_points, _ = points.shape
        if point_idxs_all is None:
            num_tuples = self.num_tuples if num_tuples is None else num_tuples
            point_idxs_all = torch.randint(
                0,
                num_points,
                (batch_size, num_tuples, self.num_more + 2),
                device=points.device,
            )

        inputs = self.prepare_tuple_inputs(points, point_descs, point_idxs_all)
        feat = self.tuple_transformer(self.tuple_encoder(inputs))
        return feat, point_idxs_all

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        if t.dim() == 0:
            t = t.unsqueeze(0).expand(feat.shape[0])
        t_embed = self.diffusion_time_embed(sinosoidal_positional_encoding(t, self.dim_embed))
        feat_in = torch.cat([feat, t_embed[:, None].repeat(1, feat.shape[1], 1), x_t], dim=-1)
        preds_gm = self.gm_encoder(feat_in)

        batch_size, num_tuples, _ = preds_gm.shape
        num_g = int(self.cfg["gm"]["num_g"])
        means, logweights = preds_gm.reshape(batch_size, num_tuples, num_g, self.joint_dim + 1).split([self.joint_dim, 1], dim=-1)
        logweights = logweights.log_softmax(dim=-2)
        log_stds = self.logstd_mlp(t_embed.detach()).reshape(batch_size, 1, 1, 1)
        return {"means": means, "logweights": logweights, "logstds": log_stds}

    @torch.no_grad()
    def sample_joint(
        self,
        batch: dict[str, torch.Tensor],
        num_tuples: int | None = None,
        point_descs: torch.Tensor | None = None,
        point_idxs_all: torch.Tensor | None = None,
        num_steps: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat, point_idxs_all = self.extract_tuple_features(
            batch,
            num_tuples=num_tuples,
            point_descs=point_descs,
            point_idxs_all=point_idxs_all,
        )

        batch_size = feat.shape[0]
        # Shared noise across tuples (matches training distribution).
        x_t = torch.randn((batch_size, self.joint_dim), device=feat.device).unsqueeze(1).expand(-1, feat.shape[1], -1).clone()
        sigmas = torch.from_numpy(1.0 - np.linspace(0.0, 1.0, num_steps, endpoint=False, dtype=np.float32)).to(feat.device)
        sigmas = torch.cat([sigmas, torch.zeros(1, device=feat.device)])
        timesteps = sigmas[:-1] * float(self.cfg["gm"]["t_scale"])

        for step_idx in range(num_steps):
            sigma = sigmas[step_idx]
            sigma_to = sigmas[step_idx + 1]
            t = timesteps[step_idx].expand(batch_size)
            gm_u = self.forward(x_t, t, feat)
            means_x0 = x_t.unsqueeze(-2) - sigma * gm_u["means"]
            weights = gm_u["logweights"].exp()
            x0_mean = (means_x0 * weights).sum(dim=-2)
            derivative = (x_t - x0_mean) / sigma.clamp_min(1e-6)
            x_t = x_t + derivative * (sigma_to - sigma)

        nocs_samples = self.denormalize_nocs(x_t[..., :6])
        scale_samples = self.denormalize_scale(x_t[..., 6:])
        return nocs_samples, scale_samples, feat, point_idxs_all
