"""Differentiable losses for 3D volume reconstruction.

``util/util_func.get_ssim_3d`` in the main project is numpy/scikit-image based and
therefore not differentiable; the VQ autoencoder needs a differentiable SSIM, so
it is implemented here with separable Gaussian windows and ``F.conv3d``.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

__all__ = ["SSIM3D", "ReconstructionLoss"]


def _gaussian_window1d(window: int, sigma: float, device, dtype) -> Tensor:
    coords = torch.arange(window, dtype=dtype, device=device) - (window - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


class SSIM3D(nn.Module):
    """Structural similarity for ``[B, 1, D, H, W]`` volumes in ``[0, 1]``.

    Uses a separable 3D Gaussian window (default 7^3, sigma 1.5) and the standard
    constants C1 = (0.01 L)^2, C2 = (0.03 L)^2.
    """

    def __init__(self, window: int = 7, sigma: float = 1.5, data_range: float = 1.0) -> None:
        super().__init__()
        if window % 2 != 1:
            raise ValueError("window must be odd")
        self.window = int(window)
        self.sigma = float(sigma)
        self.data_range = float(data_range)

    def _kernel(self, x: Tensor) -> Tensor:
        g = _gaussian_window1d(self.window, self.sigma, x.device, x.dtype)
        k = g[:, None, None] * g[None, :, None] * g[None, None, :]
        return k[None, None]                      # [1, 1, w, w, w]

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        with torch.autocast(device_type=pred.device.type, enabled=False):
            return self._forward_fp32(pred.float(), target.float())

    def _forward_fp32(self, pred: Tensor, target: Tensor) -> Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
        w = self._kernel(pred)
        pad = self.window // 2
        c1 = (0.01 * self.data_range) ** 2
        c2 = (0.03 * self.data_range) ** 2

        mu_x = F.conv3d(pred, w, padding=pad)
        mu_y = F.conv3d(target, w, padding=pad)
        mu_xx = mu_x * mu_x
        mu_yy = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_xx = (F.conv3d(pred * pred, w, padding=pad) - mu_xx).clamp_min(0)
        sigma_yy = (F.conv3d(target * target, w, padding=pad) - mu_yy).clamp_min(0)
        sigma_xy = F.conv3d(pred * target, w, padding=pad) - mu_xy
        # Finite-precision cancellation can violate Cauchy-Schwarz and yield SSIM>1.
        limit = torch.sqrt((sigma_xx * sigma_yy).clamp_min(1e-20))
        sigma_xy = torch.maximum(torch.minimum(sigma_xy, limit), -limit)

        num = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
        den = (mu_xx + mu_yy + c1) * (sigma_xx + sigma_yy + c2)
        return (num / den.clamp_min(1e-8)).mean()


class ReconstructionLoss(nn.Module):
    """``L1 + ssim_weight * (1 - SSIM)`` plus the VQ commitment term.

    The L1 term drives fidelity, the SSIM term keeps local contrast and edges --
    plain L1 alone makes 3D autoencoders visibly blurry.
    """

    def __init__(self, ssim_weight: float = 0.5) -> None:
        super().__init__()
        self.ssim_weight = float(ssim_weight)
        self.ssim = SSIM3D()

    def forward(self, pred: Tensor, target: Tensor) -> dict[str, Tensor]:
        l1 = F.l1_loss(pred, target)
        ssim_val = self.ssim(pred, target)
        ssim_loss = 1.0 - ssim_val
        total = l1 + self.ssim_weight * ssim_loss
        return {
            "loss": total,
            "l1": l1.detach(),
            "ssim": ssim_val.detach(),
        }
