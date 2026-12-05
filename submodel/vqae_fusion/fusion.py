"""H + scale * Conv1x1(Q_frozen(Conv1x1(H))), optionally GT supervised.

The main decoder uses XYZ axes, while SimpleITK GT / VQ-AE use ZYX.
Only the detached teacher target is transposed; inference never consumes GT.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from submodel.vqae.encoder import VolumeEncoder3D
from submodel.vqae.vq import VectorQuantizer
from .weights import read_weights, component_state, codebook_tensor


class FrozenVQResidualFusion(nn.Module):
    def __init__(self, conf, channels=256):
        super().__init__()
        get = conf.get
        self.after_block = int(get('after_block', 2))
        self.residual_scale = float(get('residual_scale', 0.1))
        self.gt_align = bool(get('gt_align', False))
        self.align_weight = float(get('align_weight', 0.1))
        if self.after_block < 1 or not math.isfinite(self.residual_scale):
            raise ValueError('vq after_block must be positive and residual_scale finite')
        if not math.isfinite(self.align_weight) or self.align_weight < 0:
            raise ValueError('vq align_weight must be finite and nonnegative')

        base = get('checkpoint', None)
        book_path = get('codebook_path', None) or base
        payload, resolved = read_weights(book_path)
        book = codebook_tensor(payload)
        k, dim = book.shape
        self.quantizer = VectorQuantizer(num_codes=k, dim=dim,
                                         chunk_size=int(get('chunk_size', 4096)),
                                         reset_interval=0)
        # Frozen lookup needs no optimizer state or EMA history. Loading an
        # exported [K,D] tensor is as valid as loading a complete VQ checkpoint.
        self.quantizer.codebook.copy_(book)
        self.quantizer.ema_weight.copy_(book)
        self.quantizer.ema_count.fill_(1)
        self.quantizer.initialized.fill_(True)
        self.quantizer.requires_grad_(False).eval()
        self.query = nn.Conv3d(channels, dim, 1)
        self.restore = nn.Conv3d(dim, channels, 1)
        # Preserve the existing trained reconstruction on the first forward.
        # Alignment supervision can still train query immediately.
        nn.init.zeros_(self.restore.weight)
        nn.init.zeros_(self.restore.bias)
        self.teacher_encoder = None
        self._target = None
        self.aux_losses = {}
        self.diagnostics = {}
        self.sources = {'codebook': str(resolved)}

        encoder_path = get('encoder_checkpoint', None) or base
        self.teacher_clamp_max = float(get('clamp_max', 0.09009))
        if self.gt_align:
            # Reuse the already-read full checkpoint when possible.
            if encoder_path and str(encoder_path) == str(book_path):
                encoder_payload, encoder_resolved = payload, resolved
            else:
                encoder_payload, encoder_resolved = read_weights(encoder_path)
            # A MAIN checkpoint also contains a 2D "encoder.*". Prefer the
            # embedded frozen 3D teacher to avoid accidentally selecting it.
            state = component_state(encoder_payload, ('vq_fusion.teacher_encoder.', 'encoder.'))
            required = ('stem.0.weight', 'down1.conv.weight', 'down2.conv.weight', 'proj.0.weight')
            if any(key not in state for key in required):
                raise ValueError('GT alignment needs a complete encoder checkpoint, not just a codebook')
            widths = (state['stem.0.weight'].shape[0], state['down1.conv.weight'].shape[0],
                      state['down2.conv.weight'].shape[0])
            use_dwt = state['stem.0.weight'].shape[1] == 8
            stage_ids = {int(key.split('.')[1]) for key in state if key.startswith('stage.')}
            self.teacher_encoder = VolumeEncoder3D(widths=widths, vq_dim=dim, use_dwt=use_dwt,
                                                   blocks_per_stage=len(stage_ids))
            # Shape differences (e.g. an unrelated 2D encoder) fail explicitly.
            self.teacher_encoder.load_state_dict(state, strict=True)
            self.teacher_encoder.requires_grad_(False).eval()
            metadata = encoder_payload.get('args', {}) if isinstance(encoder_payload, dict) else {}
            if isinstance(metadata, dict) and metadata.get('clamp_max') is not None:
                self.teacher_clamp_max = float(metadata['clamp_max'])
            self.sources['encoder'] = str(encoder_resolved)
        if not math.isfinite(self.teacher_clamp_max) or self.teacher_clamp_max <= 0:
            raise ValueError('GT teacher clamp_max must be positive and finite')
        # Persist the actual pretraining intensity scale in main checkpoints.
        self.register_buffer('teacher_scale', torch.tensor(self.teacher_clamp_max, dtype=torch.float32))
        print(f'[vq_fusion] K={k}, dim={dim}, after_block={self.after_block}, '
              f'GT alignment={self.gt_align}, sources={self.sources}')

    def train(self, mode=True):
        super().train(mode)
        # Parent model.train() must NEVER enable EMA/restarts or teacher updates.
        self.quantizer.eval()
        if self.teacher_encoder is not None:
            self.teacher_encoder.eval()
        if not mode:
            self.clear_step()
        return self

    def clear_step(self):
        self._target = None
        self.aux_losses = {}
        self.diagnostics = {}

    @torch.no_grad()
    def prepare_teacher(self, gt_zyx):
        """Called before the training forward, under the trainer's AMP context."""
        self.clear_step()
        if not self.training or not self.gt_align or self.align_weight == 0:
            return
        if gt_zyx.ndim == 3:
            gt_zyx = gt_zyx[None, None]
        if gt_zyx.ndim != 5 or gt_zyx.shape[1] != 1:
            raise ValueError('GT teacher expects [D,H,W] or [B,1,D,H,W] in ZYX order')
        normalized = gt_zyx.float().clamp_min(0).minimum(self.teacher_scale) / self.teacher_scale
        z = self.teacher_encoder(normalized)
        target = self.quantizer(z).quantized
        self._target = target.permute(0, 1, 4, 3, 2).contiguous().detach()

    def forward(self, h):
        # Do not wrap this path in no_grad: STE must train the query projection.
        self.aux_losses = {}
        z = self.query(h)
        target, self._target = self._target, None
        if self.training and self.gt_align and self.align_weight > 0:
            if target is None:
                raise RuntimeError('Call prepare_teacher(GT) before the training forward')
            if target.shape != z.shape:
                raise ValueError(f'GT target {target.shape} != query {z.shape}; '
                                 'use train_scale=4 and matching physical/axis grids')
            with torch.autocast(device_type=z.device.type, enabled=False):
                self.aux_losses['vq_align_loss'] = F.l1_loss(z.float(), target.float()) * self.align_weight
        result = self.quantizer(z)
        self.diagnostics = {'vq_perplexity': result.perplexity.detach(),
                            'vq_active_codes': result.active_codes.detach(),
                            'vq_quant_error': result.quant_error.detach()}
        return h + self.residual_scale * self.restore(result.quantized)
