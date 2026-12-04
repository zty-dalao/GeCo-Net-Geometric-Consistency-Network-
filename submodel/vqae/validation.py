"""Fixed held-out patch evaluation and optional spatial-code ablation."""
from pathlib import Path
import math
import numpy as np
import torch
from PIL import Image


@torch.no_grad()
def validate(model, loader, criterion, device, amp=False, image_path=None, ablation=False):
    previous_mode = model.training
    model.eval()
    sums, count = {}, 0
    histogram = None
    try:
        for batch in loader:
            batch = batch.to(device)
            with torch.autocast(device_type=torch.device(device).type,
                                dtype=torch.float16, enabled=amp):
                out = model(batch)
            recon = out['recon'].float()
            metrics = criterion(recon, batch.float())
            values = {'loss': metrics['loss'], 'l1': metrics['l1'], 'ssim': metrics['ssim'],
                      'mse': (recon - batch).square().mean()}
            if 'vq_loss' in out:
                values.update(vq_loss=out['vq_loss'], quant_error=out['quant_error'])
                hist = torch.bincount(out['indices'].flatten(), minlength=model.vq.num_codes)
                histogram = hist if histogram is None else histogram + hist
            if ablation and model.vq is not None:
                # Reuse the exact AMP quantization from the reference pass.
                # Re-encoding in FP32 could select different codes and confound
                # spatial-shuffle effects with mixed-precision differences.
                q = out['quantized']
                # Fixed local generator: no effect on training RNG or codebook.
                gen = torch.Generator(device=q.device).manual_seed(123)
                order = torch.randperm(q[0, 0].numel(), generator=gen, device=q.device)
                shuffled = q.flatten(2)[:, :, order].reshape_as(q)
                with torch.autocast(device_type=torch.device(device).type,
                                    dtype=torch.float16, enabled=amp):
                    corrupted = model.decoder(model.pre_decoder(shuffled)).float()
                values['shuffled_l1'] = (corrupted - batch).abs().mean()
            n = len(batch)
            for name, value in values.items():
                v = float(value)
                if not math.isfinite(v):
                    raise FloatingPointError(f'non-finite validation {name}')
                sums[name] = sums.get(name, 0.) + v * n
            if count == 0 and image_path:
                # Rows: axial/coronal/sagittal. Columns: GT/reconstruction/abs error.
                gt, pred = batch[0, 0].float().cpu().numpy(), recon[0, 0].cpu().numpy()
                rows = []
                for axis in range(3):
                    a = np.take(gt, gt.shape[axis] // 2, axis=axis)
                    b = np.take(pred, pred.shape[axis] // 2, axis=axis)
                    rows.append(np.concatenate([a, b, np.abs(a - b)], axis=1))
                view = np.concatenate(rows, axis=0)
                path = Path(image_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray((np.clip(view, 0, 1) * 255).astype(np.uint8)).save(path)
                np.savez_compressed(path.with_suffix('.npz'), gt=gt, recon=pred)
            count += n
        if count == 0:
            raise ValueError('validation loader is empty')
        result = {k: v / count for k, v in sums.items()}
        result['psnr'] = -10 * math.log10(max(result['mse'], 1e-12))
        if histogram is not None:
            p = histogram.double() / histogram.sum()
            result.update(perplexity=float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum())),
                          active_codes=int((histogram > 0).sum()), max_code_share=float(p.max()))
        return result
    finally:
        model.train(previous_mode)
