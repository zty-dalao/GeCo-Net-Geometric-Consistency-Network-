"""An O(V) quaternion global relation mixer.

The module operates on per-voxel multi-view features.  It does not enumerate
view pairs.  Each view is encoded independently with shared weights, two
permutation-invariant global quaternion summaries are formed, and their
channel-wise Hamilton product provides a compact higher-order relation.

Expected input layout:
    latent:  [V, C, N]  (V views, C real feature channels, N voxels)
    geometry:[V, G, N]  (per-view geometry for the same voxels)

The output layout is:
    fused:   [C, N]

The real channel count C must be divisible by four because every group of four
real channels is represented as one quaternion channel.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn


def hamilton_product(a: Tensor, b: Tensor) -> Tensor:
    """Compute channel-wise Hamilton products.

    Args:
        a: Tensor shaped [..., Q, 4], ordered as [real, i, j, k].
        b: Tensor shaped [..., Q, 4], same shape as ``a``.

    Returns:
        Tensor shaped [..., Q, 4].  The product is channel-wise: quaternion
        channel q in ``a`` is multiplied by channel q in ``b``.
    """
    if a.shape[-1] != 4 or b.shape[-1] != 4:
        raise ValueError(
            "hamilton_product expects broadcastable shapes [..., Q, 4], "
            f"got {tuple(a.shape)} and {tuple(b.shape)}"
        )

    try:
        a, b = torch.broadcast_tensors(a, b)
    except RuntimeError as exc:
        raise ValueError(
            "hamilton_product expects broadcastable shapes [..., Q, 4], "
            f"got {tuple(a.shape)} and {tuple(b.shape)}"
        ) from exc

    ar, ai, aj, ak = a.unbind(dim=-1)
    br, bi, bj, bk = b.unbind(dim=-1)

    real = ar * br - ai * bi - aj * bj - ak * bk
    imag_i = ar * bi + ai * br + aj * bk - ak * bj
    imag_j = ar * bj - ai * bk + aj * br + ak * bi
    imag_k = ar * bk + ai * bj - aj * bi + ak * br
    return torch.stack((real, imag_i, imag_j, imag_k), dim=-1)


class QuaternionChannelMix(nn.Module):
    """Optional 1x1 quaternion channel mixing.

    For output quaternion channel o:

        y_o = sum_c W[o, c] ⊗ x_c + bias[o]

    This is disabled by default because the channel-wise Hamilton product is
    the cheaper option for large CBCT voxel chunks.
    """

    def __init__(self, channels: int, bias: bool = True) -> None:
        super().__init__()
        self.channels = int(channels)
        self.weight = nn.Parameter(torch.empty(channels, channels, 4))
        self.bias = nn.Parameter(torch.zeros(channels, 4)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        # x: [N, Cin, 4], weight: [Cout, Cin, 4]
        if x.ndim != 3 or x.shape[1] != self.channels or x.shape[2] != 4:
            raise ValueError(
                "QuaternionChannelMix expects [N, channels, 4], "
                f"got {tuple(x.shape)}"
            )

        xr, xi, xj, xk = x.unbind(dim=-1)
        wr, wi, wj, wk = self.weight.unbind(dim=-1)

        real = torch.einsum("nc,oc->no", xr, wr)
        real = real - torch.einsum("nc,oc->no", xi, wi)
        real = real - torch.einsum("nc,oc->no", xj, wj)
        real = real - torch.einsum("nc,oc->no", xk, wk)

        imag_i = torch.einsum("nc,oc->no", xr, wi)
        imag_i = imag_i + torch.einsum("nc,oc->no", xi, wr)
        imag_i = imag_i + torch.einsum("nc,oc->no", xj, wk)
        imag_i = imag_i - torch.einsum("nc,oc->no", xk, wj)

        imag_j = torch.einsum("nc,oc->no", xr, wj)
        imag_j = imag_j - torch.einsum("nc,oc->no", xi, wk)
        imag_j = imag_j + torch.einsum("nc,oc->no", xj, wr)
        imag_j = imag_j + torch.einsum("nc,oc->no", xk, wi)

        imag_k = torch.einsum("nc,oc->no", xr, wk)
        imag_k = imag_k + torch.einsum("nc,oc->no", xi, wj)
        imag_k = imag_k - torch.einsum("nc,oc->no", xj, wi)
        imag_k = imag_k + torch.einsum("nc,oc->no", xk, wr)

        y = torch.stack((real, imag_i, imag_j, imag_k), dim=-1)
        if self.bias is not None:
            y = y + self.bias.unsqueeze(0)
        return y


class QuaternionGlobalSetMixer(nn.Module):
    """Fast permutation-invariant quaternion multi-view aggregator.

    The module uses O(V) view processing and never constructs VxV pair
    tensors.  It is intended to replace the current ``adafusor`` while keeping
    the same ``[C, N]`` output convention.

    Args:
        feature_channels: Number of real feature channels, e.g. 256.
        geometry_channels: Number of geometry channels per view.
        hidden_quaternions: Number of quaternion channels used internally.
        output_channels: Number of real output channels. Defaults to the input.
        mix_channels: Enable an additional quaternion 1x1 channel mixer.
        dropout: Dropout used in the real-valued projection heads.
    """

    def __init__(
        self,
        feature_channels: int = 256,
        geometry_channels: int = 4,
        hidden_quaternions: Optional[int] = None,
        output_channels: Optional[int] = None,
        mix_channels: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if feature_channels % 4 != 0:
            raise ValueError("feature_channels must be divisible by 4")

        self.feature_channels = int(feature_channels)
        self.geometry_channels = int(geometry_channels)
        # 默认使用一半的四元数通道，避免在 20×POINT_CHUNK_SIZE 上
        # 构造过宽的 Linear 激活。最终仍由 output_head 恢复到 C_out。
        self.hidden_quaternions = int(hidden_quaternions or max(8, feature_channels // 8))
        self.hidden_real = 4 * self.hidden_quaternions
        self.output_channels = int(output_channels or feature_channels)

        input_dim = self.feature_channels + self.geometry_channels
        self.view_encoder = nn.Sequential(
            nn.Linear(input_dim, self.hidden_real),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_real, self.hidden_real),
        )
        self.second_summary_encoder = nn.Sequential(
            nn.Linear(self.hidden_real, self.hidden_real),
            nn.GELU(),
            nn.Linear(self.hidden_real, self.hidden_real),
        )

        # q_i、q_i⊗A、A⊗q_i、R 先在四元数空间逐元素相加，
        # 只把一个紧凑的关系上下文送入 Linear，避免 4 倍通道拼接造成 OOM。
        update_dim = self.hidden_real + self.geometry_channels
        self.update_head = nn.Sequential(
            nn.Linear(update_dim, self.hidden_real),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_real, self.hidden_real),
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(self.hidden_real + self.geometry_channels, self.hidden_real // 2),
            nn.GELU(),
            nn.Linear(self.hidden_real // 2, 1),
        )
        self.output_head = nn.Sequential(
            nn.Linear(self.hidden_real, self.output_channels),
            nn.GELU(),
        )
        self.channel_mix = (
            QuaternionChannelMix(self.hidden_quaternions)
            if mix_channels
            else nn.Identity()
        )

    def _validate_inputs(self, latent: Tensor, geometry: Tensor) -> None:
        if latent.ndim != 3 or geometry.ndim != 3:
            raise ValueError("latent and geometry must be shaped [V, C, N] and [V, G, N]")
        if latent.shape[0] != geometry.shape[0] or latent.shape[2] != geometry.shape[2]:
            raise ValueError(
                "latent and geometry must have matching V and N dimensions, "
                f"got {tuple(latent.shape)} and {tuple(geometry.shape)}"
            )
        if latent.shape[1] != self.feature_channels:
            raise ValueError(
                f"expected {self.feature_channels} feature channels, got {latent.shape[1]}"
            )
        if geometry.shape[1] != self.geometry_channels:
            raise ValueError(
                f"expected {self.geometry_channels} geometry channels, got {geometry.shape[1]}"
            )

    def forward(
        self,
        latent: Tensor,
        geometry: Tensor,
        return_details: bool = False,
    ) -> Tensor | Tuple[Tensor, Dict[str, Tensor]]:
        """Fuse view features for every voxel.

        Args:
            latent: [V, C, N].
            geometry: [V, G, N].  Recommended channels are normalized u, v,
                sin(theta), cos(theta), optionally extended with ray direction
                and visibility features.
            return_details: Return intermediate summaries for debugging.
        """
        self._validate_inputs(latent, geometry)
        views, _, points = latent.shape

        # [V, C, N] -> [V, N, C]; all view operations below share parameters.
        feat = latent.transpose(1, 2)
        geom = geometry.transpose(1, 2)
        view_input = torch.cat((feat, geom), dim=-1)

        encoded = self.view_encoder(view_input)
        q = encoded.reshape(views, points, self.hidden_quaternions, 4)

        # Permutation-invariant global quaternion summaries.
        summary_a = q.mean(dim=0)  # [N, Q, 4]
        summary_b = self.second_summary_encoder(encoded).reshape(
            views, points, self.hidden_quaternions, 4
        ).mean(dim=0)

        # Higher-order multi-view relation without enumerating view pairs.
        global_relation = hamilton_product(summary_a, summary_b)  # [N, Q, 4]
        global_relation = self.channel_mix(global_relation)

        q_a = hamilton_product(q, summary_a.unsqueeze(0))
        a_q = hamilton_product(summary_a.unsqueeze(0), q)
        relation_expand = global_relation.unsqueeze(0).expand(views, -1, -1, -1)
        relation_context = q + q_a + a_q + relation_expand
        update_input = torch.cat(
            (relation_context.reshape(views, points, -1), geom),
            dim=-1,
        )

        updated = self.update_head(update_input)
        confidence = torch.sigmoid(
            self.confidence_head(torch.cat((updated, geom), dim=-1))
        )

        # Confidence-weighted, non-softmax, permutation-invariant fusion.
        fused = (updated * confidence).sum(dim=0)
        fused = fused / (confidence.sum(dim=0) + 1e-6)
        fused = self.output_head(fused)
        fused = fused.transpose(0, 1)  # [C_out, N]

        if not return_details:
            return fused
        details = {
            "summary_a": summary_a,
            "summary_b": summary_b,
            "global_relation": global_relation,
            "updated_views": updated,
            "confidence": confidence,
        }
        return fused, details


__all__ = ["QuaternionGlobalSetMixer", "hamilton_product"]
