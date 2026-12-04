"""Vector quantizer with EMA codebook updates and dead-code restarts.

Shapes: input ``[B, C, D, H, W]`` (or any trailing spatial dims).  The codebook
lives in the ``C``-dimensional space and is shared across all spatial positions.

Why EMA instead of gradient updates
-----------------------------------
With a small corpus (a few hundred dental volumes) gradient-based codebook
updates are unstable and collapse quickly.  EMA (as in the original VQ-VAE)
tracks the cluster means directly, and combined with dead-code restarts it keeps
``perplexity`` in a usable range.

Why dead-code restarts
----------------------
Spatially correlated features mean a handful of codes can absorb most positions
early in training.  Every ``reset_interval`` steps we replace codes whose EMA
count has collapsed with randomly drawn live features, which re-injects capacity.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

__all__ = ["VectorQuantizer", "VQOutput"]


class VQOutput(NamedTuple):
    quantized: Tensor      # straight-through quantized feature, same shape as input
    indices: Tensor        # [B, ...] integer codes, same spatial shape as input
    loss: Tensor           # commitment loss (scalar), weighted by `commitment`
    perplexity: Tensor     # scalar, exp(-sum p log p) over code usage
    quant_error: Tensor    # scalar, ||z - z_q|| / ||z||
    active_codes: Tensor   # scalar, number of codes used in this batch
    dead_codes: Tensor     # scalar, codes whose EMA count is below the threshold
    usage: Tensor          # [K] normalised usage histogram of this batch


class VectorQuantizer(nn.Module):
    """EMA vector quantizer.

    Args:
        num_codes: codebook size K.
        dim: codebook dimension (must match the channel count of the input).
        commitment: weight of the commitment loss.
        decay: EMA decay for the codebook statistics.
        eps: smoothing constant for the EMA counts.
        reset_threshold: EMA count below which a code is considered dead.
        reset_interval: how often (in forward calls) to attempt dead-code restarts.
    """

    def __init__(
        self,
        num_codes: int = 1024,
        dim: int = 64,
        commitment: float = 0.25,
        decay: float = 0.99,
        eps: float = 1e-5,
        reset_threshold: float = 0.1,
        reset_interval: int = 500,
        max_reset_fraction: float = 0.01,
        chunk_size: int = 4096,
        restart_grace: int = 100,
    ) -> None:
        super().__init__()
        self.num_codes = int(num_codes)
        self.dim = int(dim)
        self.commitment = float(commitment)
        self.decay = float(decay)
        self.eps = float(eps)
        self.reset_threshold = float(reset_threshold)
        self.reset_interval = int(reset_interval)
        self.max_reset_fraction = float(max_reset_fraction)
        self.chunk_size = int(chunk_size)
        self.restart_grace = int(restart_grace)
        if min(self.num_codes, self.dim, self.chunk_size) < 1 or not 0 <= decay < 1:
            raise ValueError('K, dim, chunk_size must be positive; decay must be in [0,1)')
        if eps <= 0 or commitment < 0 or reset_threshold < 0 or reset_interval < 0:
            raise ValueError('invalid EMA/commitment settings')
        if not 0 <= max_reset_fraction <= 1 or restart_grace < 0:
            raise ValueError('invalid restart settings')

        embed = torch.randn(self.num_codes, self.dim)
        self.register_buffer("codebook", embed)
        self.register_buffer("ema_count", torch.zeros(self.num_codes))
        self.register_buffer("ema_weight", embed.clone())
        self.register_buffer("initialized", torch.zeros(1, dtype=torch.bool))
        self.register_buffer("forward_calls", torch.zeros(1, dtype=torch.long))
        self.register_buffer('code_age', torch.zeros(self.num_codes, dtype=torch.long))
        self.register_buffer('total_restarts', torch.zeros((), dtype=torch.long))

    # ------------------------------------------------------------------ utils
    @torch.no_grad()
    def _flatten(self, z: Tensor) -> Tensor:
        """``[B, C, ...] -> [N, C]`` with channels last.

        This single helper exists because the flattening order is easy to get
        wrong -- and getting it wrong silently ruins the k-means initialisation
        (``z.reshape(-1, C)`` would slice along the *last spatial* axis instead of
        the channel axis, producing meaningless "vectors").
        """
        return z.permute(0, *range(2, z.ndim), 1).reshape(-1, self.dim)

    @torch.no_grad()
    def _nearest(self, flat, centers):
        # Bounded distance memory, no lookup autograd graph.
        return torch.cat([
            torch.cdist(chunk, centers, compute_mode='donot_use_mm_for_euclid_dist').argmin(1)
            for chunk in flat.split(self.chunk_size)
        ])

    @torch.no_grad()
    def _kmeans_init(self, z: Tensor) -> None:
        """One-shot k-means over the first batch; far better than random init."""
        flat = self._flatten(z)
        n = flat.shape[0]
        # subsample for speed
        if n > 50_000:
            idx = torch.randperm(n, device=flat.device)[:50_000]
            flat = flat[idx]
        # simple Lloyd iterations on a random subset
        picks = (torch.randperm(len(flat), device=flat.device)[:self.num_codes]
                 if len(flat) >= self.num_codes else
                 torch.randint(len(flat), (self.num_codes,), device=flat.device))
        centroids = flat[picks].clone()
        for _ in range(10):
            assign = self._nearest(flat, centroids)
            counts = torch.bincount(assign, minlength=self.num_codes).to(flat.dtype)
            sums = torch.zeros_like(centroids)
            sums.index_add_(0, assign, flat)
            nonzero = counts > 0
            centroids[nonzero] = sums[nonzero] / counts[nonzero, None]
        counts = counts.clamp_min(1)
        weights = centroids * counts[:, None]
        if not torch.isfinite(centroids).all() or not torch.isfinite(weights).all():
            raise FloatingPointError('non-finite k-means statistics; initialization aborted')
        self.codebook.copy_(centroids)
        self.ema_weight.copy_(weights)
        self.ema_count.copy_(counts)
        self.initialized.fill_(True)

    @torch.no_grad()
    def _ema_update(self, flat: Tensor, indices: Tensor) -> None:
        batch_count = torch.bincount(indices, minlength=self.num_codes).float()
        batch_sum = torch.zeros_like(self.ema_weight).index_add_(0, indices, flat)
        new_count = self.ema_count * self.decay + batch_count * (1 - self.decay)
        new_weight = self.ema_weight * self.decay + batch_sum * (1 - self.decay)

        # Numerator and denominator use the same count mass. Do not normalize
        # counts into probabilities before dividing accumulated feature sums.
        centers = new_weight / new_count.clamp_min(self.eps)[:, None]
        if not all(torch.isfinite(t).all() for t in (new_count, new_weight, centers)):
            raise FloatingPointError('non-finite EMA statistics; codebook not modified')
        self.ema_count.copy_(new_count)
        self.ema_weight.copy_(new_weight)
        self.codebook.copy_(centers)
        self.code_age.add_(1)

    @torch.no_grad()
    def _dead_mask(self) -> Tensor:
        """Codes whose EMA count is far below the average.

        The threshold is *relative* to the mean count on purpose: an absolute
        threshold mis-fires during EMA warm-up (all counts are still near the
        epsilon floor, so almost every code looks dead for the first tens of
        steps) and its scale depends on the number of spatial positions per step.
        """
        mean_count = self.ema_count.mean().clamp_min(1e-8)
        return self.ema_count < self.reset_threshold * mean_count

    @torch.no_grad()
    def _restart_dead_codes(self, flat: Tensor) -> int:
        dead = self._dead_mask() & (self.code_age >= self.restart_grace)
        n_dead = int(dead.sum().item())
        if n_dead == 0:
            return 0
        # Never recycle a large fraction at once: early in training the usage
        # distribution is still long-tailed and a full sweep would wipe the
        # k-means initialisation.  Reset at most `max_reset_fraction * K` codes.
        if self.max_reset_fraction == 0:
            return 0
        cap = max(1, int(self.max_reset_fraction * self.num_codes))
        if n_dead > cap:
            # reset the least-used codes first
            order = torch.argsort(self.ema_count.masked_fill(~dead, float('inf')))
            dead = torch.zeros_like(dead)
            dead[order[:cap]] = True
            n_dead = cap
        n_dead = min(n_dead, self.num_codes - 1)
        idx = torch.randint(flat.shape[0], (n_dead,), device=flat.device)
        dead_idx = dead.nonzero(as_tuple=True)[0][:n_dead]
        self.codebook[dead_idx] = flat[idx]
        mass = self.ema_count.mean().clamp_min(1)
        self.ema_weight[dead_idx] = flat[idx] * mass
        self.ema_count[dead_idx] = mass
        self.code_age[dead_idx] = 0
        self.total_restarts.add_(n_dead)
        return n_dead

    # ---------------------------------------------------------------- forward
    def forward(self, z: Tensor) -> VQOutput:
        with torch.autocast(device_type=z.device.type, enabled=False):
            return self._forward_fp32(z)

    def _forward_fp32(self, z: Tensor) -> VQOutput:
        if z.ndim < 3 or z.numel() == 0 or z.shape[1] != self.dim:
            raise ValueError(f"expected nonempty [B,{self.dim},...], got {tuple(z.shape)}")

        # Quantisation is always done in float32: under AMP the encoder emits
        # float16, and both `cdist` and the EMA statistics are accuracy critical.
        input_dtype = z.dtype
        z = z.float()
        if not torch.isfinite(z).all() or not torch.isfinite(self.codebook).all():
            raise FloatingPointError('non-finite VQ input/codebook; EMA update aborted')

        if not bool(self.initialized):
            if not self.training:
                raise RuntimeError('VQ is uninitialized; train or load a trained checkpoint before eval')
            self._kmeans_init(z)

        spatial = z.shape[2:]
        flat = self._flatten(z)                            # [N, C]

        # nearest code
        indices = self._nearest(flat.detach(), self.codebook)
        quantized = self.codebook[indices]                 # [N, C]

        if self.training:
            self._ema_update(flat, indices)
            self.forward_calls += 1
            if self.reset_interval > 0 and int(self.forward_calls.item()) % self.reset_interval == 0:
                self._restart_dead_codes(flat)

        # straight-through estimator
        quantized = z + (quantized.reshape(z.shape[0], *spatial, self.dim)
                         .permute(0, z.ndim - 1, *range(1, z.ndim - 1))
                         - z).detach()
        commitment = F.mse_loss(z, quantized.detach()) * self.commitment

        # diagnostics
        p = torch.bincount(indices, minlength=self.num_codes).to(torch.float64)
        p = p / p.sum().clamp_min(1.0)
        perplexity = torch.exp(-(p * (p + 1e-12).log()).sum())
        quant_error = (z.detach() - quantized.detach()).norm() / z.detach().norm().clamp_min(1e-8)
        active = (p > 0).sum().to(torch.float32)
        dead = self._dead_mask().sum().to(torch.float32)

        return VQOutput(
            quantized=quantized.to(input_dtype),
            indices=indices.reshape(*z.shape[:1], *spatial),
            loss=commitment,
            perplexity=perplexity.to(torch.float32),
            quant_error=quant_error.to(torch.float32),
            active_codes=active,
            dead_codes=dead,
            usage=p.to(torch.float32),
        )
