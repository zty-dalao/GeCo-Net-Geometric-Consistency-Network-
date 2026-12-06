"""Inference-time DiffVox refinement for the dental CBCT geometry.

The feed-forward reconstruction initializes a residual voxel grid. One step is
one balanced multi-view ray minibatch and one Adam update, not a full ray epoch.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class DiffVoxStep:
    step: int
    loss_before: float
    projection_loss_after: float
    projection_loss: float
    tv_loss: float
    init_loss: float
    elapsed_seconds: float
    callback_seconds: float = 0.0


def _load_diffvox_dependencies(diffvox_root: str | Path):
    root = Path(diffvox_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"DiffVox root does not exist: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        import torchio as tio
        from diffdrr.drr import DRR
        from diffvox.reconstruct import TVLoss3D
    except ImportError as exc:
        raise RuntimeError(
            "DiffVox refinement requires diffdrr and torchio. Install the local "
            "DiffVox dependencies without replacing the existing PyTorch build."
        ) from exc
    return tio, DRR, TVLoss3D


def _three_floats(value, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32).flatten()
    if tensor.numel() != 3:
        raise ValueError(f"{name} must have three values, got {tuple(tensor.shape)}")
    return tensor


def _make_subject(tio, volume_xyz: torch.Tensor, volume_origin, volume_phy):
    if volume_xyz.ndim != 3:
        raise ValueError(f"Expected [X,Y,Z], got {tuple(volume_xyz.shape)}")
    origin = _three_floats(volume_origin, "volume_origin").cpu().numpy()
    physical = _three_floats(volume_phy, "volume_phy").cpu().numpy()
    resolution = np.asarray(volume_xyz.shape, dtype=np.float32)
    if np.any(resolution <= 1) or np.any(physical <= 0):
        raise ValueError("Volume resolution and physical size must be positive")

    # This repository samples the volume with align_corners=True. Therefore,
    # the first-to-last voxel-center distance is physical/(resolution - 1).
    spacing = physical / (resolution - 1.0)
    affine = np.eye(4, dtype=np.float32)
    affine[0, 0], affine[1, 1], affine[2, 2] = spacing.tolist()
    affine[:3, 3] = origin
    cpu = volume_xyz.detach().float().cpu().unsqueeze(0)
    volume = tio.ScalarImage(tensor=cpu, affine=affine)
    density = tio.ScalarImage(tensor=cpu.clone(), affine=affine)
    return tio.Subject(
        volume=volume,
        density=density,
        mask=None,
        orientation=None,
        reorient=torch.eye(4, dtype=torch.float32),
    )


def _sample_balanced_rays(
    poses: torch.Tensor,
    projections: torch.Tensor,
    rays_per_step: int,
    generator: torch.Generator,
    device: torch.device,
):
    if projections.ndim == 4:
        if projections.shape[1] != 1:
            raise ValueError("Projection channel count must be one")
        projections = projections[:, 0]
    if projections.ndim != 3:
        raise ValueError(f"Expected [V,H,W], got {tuple(projections.shape)}")
    if poses.ndim != 2 or poses.shape[1] != 12:
        raise ValueError(f"Expected poses [V,12], got {tuple(poses.shape)}")
    views, height, width = projections.shape
    if poses.shape[0] != views:
        raise ValueError("Projection and pose view counts differ")
    if rays_per_step < views:
        raise ValueError("rays_per_step must be at least the view count")

    per_view = math.ceil(rays_per_step / views)
    view_ids = torch.arange(views).repeat_interleave(per_view)[:rays_per_step]
    pixel_ids = torch.randint(
        height * width, (rays_per_step,), generator=generator, dtype=torch.int64
    )
    order = torch.randperm(rays_per_step, generator=generator)
    view_ids, pixel_ids = view_ids[order], pixel_ids[order]
    rows = torch.div(pixel_ids, width, rounding_mode="floor")
    cols = pixel_ids.remainder(width)

    selected = poses.detach().float().cpu()[view_ids]
    sources = selected[:, :3]
    detectors = selected[:, 3:6]
    uvectors = selected[:, 6:9]
    vvectors = selected[:, 9:12]
    pixel00 = (
        detectors
        - ((width - 1.0) / 2.0) * uvectors
        - ((height - 1.0) / 2.0) * vvectors
    )
    targets = (
        pixel00
        + cols[:, None].float() * uvectors
        + rows[:, None].float() * vvectors
    )
    measured = projections.detach().float().cpu()[view_ids, rows, cols]
    return (
        sources.unsqueeze(0).to(device),
        targets.unsqueeze(0).to(device),
        measured.reshape(1, 1, -1).to(device),
    )


@torch.enable_grad()
def refine_volume_with_diffvox(
    initial_volume_zyx: torch.Tensor,
    projections: torch.Tensor,
    poses: torch.Tensor,
    volume_origin,
    volume_phy,
    *,
    steps: int,
    lr: float = 1e-4,
    rays_per_step: int = 16384,
    n_points: int = 300,
    tv_coeff: float = 0.1,
    init_coeff: float = 0.1,
    clamp_max: float = 0.09009,
    diffvox_root: str | Path = "../DiffVox",
    seed: int = 2026,
    step_callback: Optional[Callable[[DiffVoxStep, torch.Tensor], None]] = None,
):
    """Run 1--5 conservative voxel updates from a feed-forward reconstruction."""
    if not 1 <= int(steps) <= 5:
        raise ValueError(f"DiffVox steps must be in [1,5], got {steps}")
    if lr <= 0 or rays_per_step <= 0 or n_points < 2:
        raise ValueError("lr/rays_per_step must be positive and n_points >= 2")
    if tv_coeff < 0 or init_coeff < 0 or clamp_max <= 0:
        raise ValueError("Invalid regularization weight or clamp_max")

    tio, DRR, TVLoss3D = _load_diffvox_dependencies(diffvox_root)
    device = initial_volume_zyx.device
    if device.type != "cuda":
        raise RuntimeError("DiffVox refinement currently requires CUDA")

    initial_zyx = initial_volume_zyx.detach().float().clamp(0.0, clamp_max)
    initial_xyz = initial_zyx.permute(2, 1, 0).contiguous()
    subject = _make_subject(tio, initial_xyz, volume_origin, volume_phy)
    sample_poses = poses.detach().float().cpu()
    sample_projections = projections.detach().float().cpu()
    height, width = int(projections.shape[-2]), int(projections.shape[-1])
    source0, detector0 = sample_poses[0, :3], sample_poses[0, 3:6]
    drr = DRR(
        subject,
        sdd=float(torch.linalg.norm(detector0 - source0).item()),
        height=height,
        width=width,
        delx=float(torch.linalg.norm(sample_poses[0, 6:9]).item()),
        dely=float(torch.linalg.norm(sample_poses[0, 9:12]).item()),
        renderer="trilinear",
        reshape=False,
        reverse_x_axis=False,
    ).to(device)

    # A bounded residual is safer than the local DiffVox checkout's broken
    # softplus initialization and is appropriate for a high-quality initializer.
    delta = torch.nn.Parameter(torch.zeros_like(initial_xyz, device=device))
    optimizer = torch.optim.Adam([delta], lr=lr)
    tv_loss_fn = TVLoss3D(1.0, "vl1")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    records: list[DiffVoxStep] = []

    def density():
        return (initial_xyz + delta).clamp(0.0, clamp_max)

    def render(source_world, target_world, current_density):
        path_length = (target_world - source_world).norm(dim=-1).unsqueeze(1)
        source_voxel = drr.affine_inverse(source_world)
        target_voxel = drr.affine_inverse(target_world)
        return drr.renderer(
            current_density,
            source_voxel,
            target_voxel,
            path_length,
            n_points=n_points,
        )

    for step in range(1, int(steps) + 1):
        start = time.perf_counter()
        source, target, measured = _sample_balanced_rays(
            sample_poses, sample_projections, rays_per_step, generator, device
        )
        optimizer.zero_grad(set_to_none=True)
        current = density()
        predicted = render(source, target, current)
        projection_loss = F.l1_loss(predicted, measured)
        tv_loss = tv_loss_fn(current[None, None]) * tv_coeff
        init_weight = init_coeff * (
            1.0 - 0.5 * (step - 1) / max(int(steps) - 1, 1)
        )
        init_loss = F.l1_loss(current, initial_xyz) * init_weight
        loss = projection_loss + tv_loss + init_loss
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            delta.copy_(
                torch.maximum(
                    torch.minimum(delta, clamp_max - initial_xyz), -initial_xyz
                )
            )
            updated = density()
            projection_after = F.l1_loss(render(source, target, updated), measured)

        record = DiffVoxStep(
            step=step,
            loss_before=float(loss.detach()),
            projection_loss_after=float(projection_after.detach()),
            projection_loss=float(projection_loss.detach()),
            tv_loss=float(tv_loss.detach()),
            init_loss=float(init_loss.detach()),
            elapsed_seconds=time.perf_counter() - start,
        )
        records.append(record)
        if step_callback is not None:
            callback_start = time.perf_counter()
            step_callback(record, updated.permute(2, 1, 0).detach().cpu())
            record.callback_seconds = time.perf_counter() - callback_start

    refined = density().permute(2, 1, 0).contiguous().detach()
    return refined, records


__all__ = ["DiffVoxStep", "refine_volume_with_diffvox"]
