"""Train the volume VQ autoencoder on ground-truth dental volumes.

Run from the repository root::

    python -m submodel.vqae.train --run-name vqae_d64_k1024
    python -m submodel.vqae.train --run-name vqae_no_vq --no-vq      # upper bound
    python -m submodel.vqae.train --run-name vqae_no_dwt --no-dwt    # A/B on the DWT
    python -m submodel.vqae.train --run-name smoke --max-steps 3 --limit-volumes 2

Only the ``train`` split of ``data/dataset_split/dental_split.json`` is used.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# allow "python submodel/vqae/train.py" as well as "-m submodel.vqae.train"
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from submodel.vqae.dataset import DentalPatchDataset, collate  # noqa: E402
from submodel.vqae.losses import ReconstructionLoss  # noqa: E402
from submodel.vqae.model import VQAutoEncoder  # noqa: E402
from submodel.vqae.validation import validate
from submodel.vqae.checkpoint import atomic_torch_save


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Volume VQ autoencoder (stage A)")
    # data
    p.add_argument("--datadir", default="dataset/dental/syn_data")
    p.add_argument("--split-json", default="data/dataset_split/dental_split.json")
    p.add_argument("--split", default="train", help="train | val | test")
    p.add_argument("--patch", type=int, default=128)
    p.add_argument("--samples-per-volume", type=int, default=8)
    p.add_argument("--clamp-max", type=float, default=0.09009, help="mu mapped to 1.0 (dental)")
    p.add_argument("--limit-volumes", type=int, default=None, help="debug: use only N volumes")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--cache-dir", default=None,
                   help="directory for the .npy volume cache; default writes next to "
                        "the .nii.gz files (use this when the dataset is read-only)")
    # model
    p.add_argument("--widths", type=int, nargs=3, default=[16, 32, 64])
    p.add_argument("--vq-dim", type=int, default=64, help="codebook dimension")
    p.add_argument("--codebook-size", type=int, default=1024, help="K")
    p.add_argument("--commitment", type=float, default=0.25, help="beta, final value")
    p.add_argument("--commitment-warmup", type=int, default=0,
                   help="linearly ramp beta from 0 to --commitment over N steps (0 = off)")
    p.add_argument("--reset-interval", type=int, default=500,
                   help="attempt a dead-code restart every N forward calls")
    p.add_argument("--max-reset-fraction", type=float, default=0.01,
                   help="never recycle more than this fraction of K per restart")
    p.add_argument('--vq-chunk-size', type=int, default=4096)
    p.add_argument('--restart-grace', type=int, default=100)
    p.add_argument('--val-split', default='val')
    p.add_argument('--val-interval', type=int, default=1, help='validate every N complete epochs')
    p.add_argument('--val-samples-per-volume', type=int, default=2)
    p.add_argument('--val-limit-volumes', type=int, default=None)
    p.add_argument('--val-ablation', action='store_true', help='also evaluate spatially shuffled quantized codes')
    p.add_argument("--ssim-weight", type=float, default=0.5)
    p.add_argument("--decoder-inplanes", type=int, default=256)
    p.add_argument("--decoder-scale", type=int, default=4)
    p.add_argument("--decoder-res-blocks", type=int, default=6)
    p.add_argument("--no-dwt", action="store_true", help="disable the db4 DWT stem")
    p.add_argument("--no-vq", action="store_true", help="continuous autoencoder baseline")
    # optimisation
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-scheduler", choices=["none", "step", "cosine", "plateau"],
                   default="none",
                   help="learning-rate schedule; 'none' keeps --lr constant")
    p.add_argument("--lr-step-size", type=int, default=50,
                   help="step scheduler: decay every N epochs")
    p.add_argument("--lr-gamma", type=float, default=0.5,
                   help="decay factor for step / plateau schedulers")
    p.add_argument("--lr-min", type=float, default=1e-6,
                   help="lower bound for cosine / plateau schedulers")
    p.add_argument("--lr-patience", type=int, default=5,
                   help="plateau scheduler: epochs without improvement before decaying")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=None, help="stop after N optimiser steps")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true")
    # bookkeeping
    p.add_argument("--run-name", default="vqae")
    p.add_argument("--output-dir", default="submodel/vqae/runs")
    p.add_argument("--resume", default=None,
                   help="path to a ckpt_*.pt to resume from (weights + optimiser + step)")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--save-interval", type=int, default=500,
                   help="save a checkpoint every N optimiser steps (0 = off)")
    p.add_argument("--save-every-epochs", type=int, default=0,
                   help="also save a checkpoint every N epochs (0 = off)")
    p.add_argument("--no-tensorboard", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p


def psnr_from_mse(mse: float, data_range: float = 1.0) -> float:
    if mse <= 0:
        return float("inf")
    return 10.0 * math.log10((data_range ** 2) / mse)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.log_interval < 1:
        raise SystemExit("--log-interval must be >= 1")
    if args.epochs < 1:
        raise SystemExit("--epochs must be >= 1")
    if args.patch < 8 or args.patch % 4 or args.decoder_scale != 4:
        raise SystemExit('--patch must be >=8 and divisible by 4; --decoder-scale must be 4')
    if args.val_interval < 1 or args.batch_size < 1 or args.val_samples_per_volume < 1:
        raise SystemExit('batch size, validation interval and validation samples must be positive')
    if args.max_steps is not None and args.max_steps < 1:
        raise SystemExit('--max-steps must be positive')
    if args.reset_interval < 0:
        raise SystemExit("--reset-interval must be >= 0")
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable; check the server PyTorch/CUDA installation')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        if args.device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(torch.device(args.device))

    run_dir = Path(args.output_dir) / args.run_name
    if not args.resume and (run_dir / 'ckpt_last.pt').exists():
        raise FileExistsError(f'{run_dir} already contains a checkpoint; use --resume or a new --run-name')
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    writer = None
    if not args.no_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(log_dir=str(run_dir / "tensorboard"))
            print(f"[vqae] tensorboard: {run_dir / 'tensorboard'}")
        except ImportError:
            print("[vqae] tensorboard not available, scalar logging disabled")

    log_file = open(run_dir / "train_log.txt", "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f'[vqae] torch={torch.__version__} device={args.device}')

    dataset = DentalPatchDataset(
        dataroot=args.datadir,
        split_json=args.split_json,
        split=args.split,
        patch=args.patch,
        samples_per_volume=args.samples_per_volume,
        clamp_max=args.clamp_max,
        augment=not args.no_augment,
        limit_volumes=args.limit_volumes,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate,
        drop_last=True,
        generator=torch.Generator(),
    )
    val_dataset = DentalPatchDataset(
        dataroot=args.datadir, split_json=args.split_json, split=args.val_split,
        patch=args.patch, samples_per_volume=args.val_samples_per_volume,
        clamp_max=args.clamp_max, augment=False, limit_volumes=args.val_limit_volumes,
        cache_dir=args.cache_dir, seed=args.seed + 10000,
    )
    overlap = set(dataset.cases) & set(val_dataset.cases)
    if overlap:
        raise ValueError(f'train/validation patient overlap: {sorted(overlap)[:5]}')
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=args.num_workers,
                            collate_fn=collate, generator=torch.Generator().manual_seed(args.seed))

    log(f"[vqae] volumes={len(dataset.cases)} patches/epoch={len(dataset)} "
        f"split={args.split} patch={args.patch}")
    log(f"[vqae] dwt={'off' if args.no_dwt else 'on'} vq={'off' if args.no_vq else 'on'} "
        f"vq_dim={args.vq_dim} K={args.codebook_size}")

    if len(loader) == 0:
        raise SystemExit(
            f"empty dataloader: {len(dataset)} patches, batch_size={args.batch_size}, "
            f"drop_last=True -> 0 batches. Lower --batch-size or raise "
            f"--samples-per-volume / the number of volumes."
        )

    model = VQAutoEncoder(
        widths=tuple(args.widths),
        vq_dim=args.vq_dim,
        num_codes=args.codebook_size,
        use_dwt=not args.no_dwt,
        use_vq=not args.no_vq,
        commitment=args.commitment,
        decoder_inplanes=args.decoder_inplanes,
        decoder_scale=args.decoder_scale,
        decoder_res_blk_num=args.decoder_res_blocks,
        reset_interval=args.reset_interval,
        max_reset_fraction=args.max_reset_fraction,
        chunk_size=args.vq_chunk_size,
        restart_grace=args.restart_grace,
    ).to(args.device)

    n_param = sum(p.numel() for p in model.parameters())
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_dec = sum(p.numel() for p in model.decoder.parameters())
    log(f"[vqae] params total={n_param/1e6:.2f}M encoder={n_enc/1e6:.2f}M decoder={n_dec/1e6:.2f}M")

    def save_checkpoint(tag: str, at_step: int) -> None:
        """Save weights and, separately, the codebook.

        The codebook is a *buffer* (EMA-updated, not gradient-updated), so it is
        written out both inside the state dict and as a standalone tensor/npy --
        that is the artefact the later bridging stage needs.
        """
        codebook = model.vq.codebook.detach().cpu() if model.vq is not None else None
        atomic_torch_save(
            {
                "model": model.state_dict(),
                "args": vars(args),
                "step": at_step,
                "codebook": codebook,
                "optim": optim.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                'format_version': 2,
                'scaler': scaler.state_dict(),
                'epoch': cursor_epoch, 'batch_in_epoch': cursor_batch,
                'epoch_loss_sum': epoch_loss_sum, 'epoch_step_count': epoch_step_count,
                'best_val': best_val,
                'data_cases': {'train': dataset.cases, 'val': val_dataset.cases},
                'vq_commitment': model.vq.commitment if model.vq is not None else None,
                'rng': {'torch': torch.get_rng_state(), 'numpy': np.random.get_state(),
                        'python': random.getstate(),
                        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
            },
            run_dir / f"ckpt_{tag}.pt",
        )
        if codebook is not None:
            atomic_torch_save(codebook, run_dir / f"codebook_{tag}.pt")
            np.save(run_dir / f"codebook_{tag}.npy", codebook.numpy())
            usage = getattr(model.vq, "ema_count", None)
            if usage is not None:
                np.save(run_dir / f"ema_count_{tag}.npy", usage.detach().cpu().numpy())

    criterion = ReconstructionLoss(ssim_weight=args.ssim_weight).to(args.device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Step/cosine advance only on successful optimizer updates. Plateau uses
    # held-out reconstruction loss at complete epoch boundaries.
    steps_per_epoch = max(1, len(loader))
    total_steps = max(1, args.epochs * steps_per_epoch)
    scheduler = None
    sched_mode = None
    if args.lr_scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optim,
            step_size=max(1, args.lr_step_size * steps_per_epoch),
            gamma=args.lr_gamma,
        )
        sched_mode = "step"
    elif args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, T_max=total_steps, eta_min=args.lr_min)
        sched_mode = "step"
    elif args.lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim, mode="min", factor=args.lr_gamma,
            patience=max(0, args.lr_patience), min_lr=args.lr_min)
        sched_mode = "epoch"
    log(f"[vqae] lr_scheduler={args.lr_scheduler} base_lr={args.lr:g} "
        f"steps_per_epoch={steps_per_epoch} total_steps={total_steps}")

    use_amp = (not args.no_amp) and args.device.startswith("cuda")
    try:
        # torch >= 2.4
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=1024)
    except (AttributeError, TypeError):
        # torch < 2.4
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp, init_scale=1024)

    step = 0
    started = time.perf_counter()
    last_lr = optim.param_groups[0]["lr"]
    start_epoch = 0
    start_batch = 0
    best_val = float('inf')
    epoch_loss_sum, epoch_step_count = 0., 0
    cursor_epoch, cursor_batch = 0, 0

    if args.resume:
        ckpt_path = Path(args.resume)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"--resume checkpoint not found: {ckpt_path}")
        try:
            state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        except TypeError:  # torch < 2.0 has no `weights_only`
            state = torch.load(ckpt_path, map_location='cpu')
        if state.get('format_version') != 2:
            raise ValueError('legacy checkpoint predates intensity-preserving encoder; start a new run')
        # Restoring LR state with a different schedule silently corrupts training.
        saved = state['args']
        keys = ('widths', 'vq_dim', 'codebook_size', 'no_dwt', 'no_vq', 'decoder_inplanes',
                'decoder_res_blocks', 'batch_size', 'samples_per_volume', 'patch', 'seed',
                'lr_scheduler', 'lr_step_size', 'lr_gamma', 'lr_min', 'lr_patience',
                'split', 'val_split', 'limit_volumes', 'clamp_max', 'commitment',
                'commitment_warmup', 'reset_interval', 'max_reset_fraction', 'restart_grace',
                'no_augment', 'no_amp', 'ssim_weight', 'grad_clip', 'weight_decay',
                'val_samples_per_volume', 'val_limit_volumes', 'val_interval', 'val_ablation')
        changed = [k for k in keys if saved.get(k) != getattr(args, k)]
        if args.lr_scheduler == 'cosine' and saved['epochs'] != args.epochs:
            changed.append('epochs (cosine horizon)')
        if changed:
            raise ValueError(f'resume configuration mismatch: {changed}')
        if state.get('data_cases') != {'train': dataset.cases, 'val': val_dataset.cases}:
            raise ValueError('resume patient lists changed; use the same train/validation split')
        model.load_state_dict(state["model"])
        if model.vq is not None:
            model.vq.commitment = state.get('vq_commitment', args.commitment)
        if state.get("optim"):
            optim.load_state_dict(state["optim"])
        if state.get("scheduler") and scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        step = int(state.get("step", 0))
        start_epoch = int(state['epoch'])
        start_batch = int(state['batch_in_epoch'])
        epoch_loss_sum = float(state['epoch_loss_sum'])
        epoch_step_count = int(state['epoch_step_count'])
        best_val = float(state['best_val'])
        scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['rng']['torch'])
        np.random.set_state(state['rng']['numpy'])
        random.setstate(state['rng']['python'])
        if torch.cuda.is_available() and state['rng']['cuda'] is not None:
            torch.cuda.set_rng_state_all(state['rng']['cuda'])
        cursor_epoch, cursor_batch = start_epoch, start_batch
        last_lr = optim.param_groups[0]["lr"]
        log(f"[vqae] resumed from {ckpt_path} at step {step} "
            f"(epoch {start_epoch}, lr {last_lr:.3e})")

    model.train()
    for epoch in range(start_epoch, args.epochs):
        if args.max_steps is not None and step >= args.max_steps:
            break
        if epoch != start_epoch or start_batch == 0:
            epoch_loss_sum = 0.0
            epoch_step_count = 0
        dataset.epoch = epoch
        loader.generator.manual_seed(args.seed + epoch)
        for batch_index, batch in enumerate(loader):
            if epoch == start_epoch and batch_index < start_batch:
                continue
            cursor_epoch, cursor_batch = epoch, batch_index + 1
            # Linear warm-up of the commitment weight.  Early on both the encoder
            # output and the (k-means initialised) codebook are far from converged;
            # pulling at full strength immediately locks the feature space onto a
            # codebook that is itself still wrong.  Ramping from 0 lets the encoder
            # organise itself by reconstruction first, then be made quantisable.
            if model.vq is not None:
                if args.commitment_warmup > 0:
                    beta = args.commitment * min(
                        1.0, step / float(args.commitment_warmup)
                    )
                else:
                    beta = args.commitment
                model.vq.commitment = beta

            batch = batch.to(args.device, non_blocking=True)
            # EMA is updated during forward; restore it if GradScaler skips the
            # optimizer update. Thus codebook, warmup and LR count accepted steps.
            vq_before = ({k: v.clone() for k, v in model.vq.named_buffers()}
                         if model.vq is not None else None)

            with torch.autocast(device_type=torch.device(args.device).type,
                                dtype=torch.float16, enabled=use_amp):
                out = model(batch)
                loss_main = criterion(out["recon"].float(), batch.float())
                loss = loss_main["loss"]
                if "vq_loss" in out:
                    loss = loss + out["vq_loss"]

            if not torch.isfinite(loss):
                if vq_before is not None:
                    for k, v in model.vq.named_buffers():
                        v.copy_(vq_before[k])
                raise FloatingPointError(f'non-finite training loss at epoch {epoch} batch {batch_index}')

            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip,
                                               error_if_nonfinite=not use_amp)
            elif not use_amp and any(p.grad is not None and not torch.isfinite(p.grad).all()
                                     for p in model.parameters()):
                raise FloatingPointError('non-finite gradients; optimizer not updated')
            old_scale = scaler.get_scale()
            scaler.step(optim)
            scaler.update()
            if scaler.get_scale() < old_scale:
                if vq_before is not None:
                    for k, v in model.vq.named_buffers():
                        v.copy_(vq_before[k])
                log(f'[vqae] skipped AMP overflow at epoch {epoch} batch {batch_index}; EMA/LR unchanged')
                continue

            # per-step schedule, strictly after optimizer.step()
            if sched_mode == "step":
                scheduler.step()

            epoch_loss_sum += float(loss.item())
            epoch_step_count += 1

            if step % args.log_interval == 0:
                with torch.no_grad():
                    mse = torch.mean((out["recon"].float() - batch.float()) ** 2).item()
                psnr = psnr_from_mse(mse)
                msg = (f"step {step:6d} ep {epoch:3d} loss {loss.item():.4f} "
                       f"l1 {float(loss_main['l1']):.4f} ssim {float(loss_main['ssim']):.4f} "
                       f"psnr {psnr:.2f}dB")
                if "perplexity" in out:
                    msg += (f" ppl {float(out['perplexity']):.1f}/"
                            f"{args.codebook_size} act {int(out['active_codes'])} "
                            f"dead {int(out['dead_codes'])} "
                            f"maxshare {float(out['usage'].max()):.3f} "
                            f"qerr {float(out['quant_error']):.3f} "
                            f"vq {float(out['vq_loss']):.4f} "
                            f"beta {model.vq.commitment:.3f}")
                if step > 0:
                    msg += f" {step / (time.perf_counter() - started):.2f} it/s"
                log(msg)

                # report LR transitions regardless of whether TensorBoard is on
                cur_lr = optim.param_groups[0]["lr"]
                if cur_lr != last_lr:
                    log(f"[vqae] lr {last_lr:.3e} -> {cur_lr:.3e} at step {step}")
                    last_lr = cur_lr

                if writer is not None:
                    writer.add_scalar("train/loss", loss.item(), step)
                    writer.add_scalar("train/l1", float(loss_main["l1"]), step)
                    writer.add_scalar("train/ssim", float(loss_main["ssim"]), step)
                    writer.add_scalar("train/psnr", psnr, step)
                    writer.add_scalar("train/lr", optim.param_groups[0]["lr"], step)
                    if "perplexity" in out:
                        ppl = max(float(out["perplexity"]), 1e-9)
                        writer.add_scalar("vq/perplexity", ppl, step)
                        writer.add_scalar("vq/usage_entropy_nats", math.log(ppl), step)
                        writer.add_scalar("vq/active_codes", float(out["active_codes"]), step)
                        writer.add_scalar("vq/dead_codes", float(out["dead_codes"]), step)
                        writer.add_scalar("vq/dead_ratio",
                                          float(out["dead_codes"]) / args.codebook_size, step)
                        writer.add_scalar("vq/quant_error", float(out["quant_error"]), step)
                        writer.add_scalar("vq/commitment_loss", float(out["vq_loss"]), step)
                        writer.add_scalar("vq/beta", float(model.vq.commitment), step)
                        writer.add_scalar("vq/codebook_norm",
                                          float(model.vq.codebook.norm()), step)
                        writer.add_scalar('vq/total_restarts', int(model.vq.total_restarts), step)
                        # a single code absorbing everything is the earliest
                        # collapse signal, earlier than perplexity
                        writer.add_scalar("vq/max_code_share",
                                          float(out["usage"].max()), step)
                        # histograms are comparatively expensive; log them sparsely
                        if step % (args.log_interval * 10) == 0:
                            writer.add_histogram("vq/code_usage",
                                                 out["usage"].detach().cpu(), step)

            step += 1
            if args.save_interval > 0 and step % args.save_interval == 0:
                save_checkpoint(f"{step:06d}", step)
                log(f"[vqae] saved ckpt_{step:06d}.pt (+ codebook)")

            if args.max_steps is not None and step >= args.max_steps:
                break

        complete_epoch = cursor_batch == len(loader)
        if complete_epoch:
            if epoch_step_count == 0:
                log('[vqae] epoch skipped during AMP scale backoff; no validation or LR step')
                cursor_epoch, cursor_batch = epoch + 1, 0
                continue
            cursor_epoch, cursor_batch = epoch + 1, 0
            if (epoch + 1) % args.val_interval == 0 or sched_mode == 'epoch':
                metrics = validate(model, val_loader, criterion, args.device, use_amp,
                                   run_dir / 'validation' / f'epoch_{epoch + 1:04d}.png', args.val_ablation)
                log(f'[vqae] validation epoch {epoch + 1}: {json.dumps(metrics)}')
                if writer:
                    for k, v in metrics.items():
                        writer.add_scalar('val/' + k, v, step)
                if sched_mode == 'epoch':
                    scheduler.step(metrics['loss'])
                if metrics['loss'] < best_val:
                    best_val = metrics['loss']
                    save_checkpoint('best', step)
            if args.save_every_epochs > 0 and (epoch + 1) % args.save_every_epochs == 0:
                save_checkpoint(f'ep{epoch + 1:04d}', step)

        if args.max_steps is not None and step >= args.max_steps:
            break

    if step == 0:
        raise FloatingPointError('no successful optimizer updates; reduce AMP scale or use --no-amp')
    if step > 0:
        metrics = validate(model, val_loader, criterion, args.device, use_amp,
                           run_dir / 'validation' / 'last.png', args.val_ablation)
        log(f'[vqae] final validation: {json.dumps(metrics)}')
        if writer:
            for k, v in metrics.items():
                writer.add_scalar('val/' + k, v, step)
        if metrics['loss'] < best_val:
            best_val = metrics['loss']
            save_checkpoint('best', step)
    save_checkpoint("last", step)

    if args.device.startswith('cuda'):
        peak = torch.cuda.max_memory_allocated(torch.device(args.device)) / 1e9
        log(f"[vqae] peak GPU memory: {peak:.2f} GB")
    if model.vq is not None:
        # use the SAME relative criterion as the dead-code logic, otherwise this
        # number disagrees with vq/dead_codes in the logs
        alive = int((~model.vq._dead_mask()).sum())
        log(f"[vqae] final codebook: {alive}/{args.codebook_size} alive "
            f"({100*alive/args.codebook_size:.1f}%), "
            f"norm={float(model.vq.codebook.norm()):.3f}")
    log(f"[vqae] done after {step} steps")
    log(f"[vqae] artefacts: {run_dir}")
    log(f"[vqae]   ckpt_last.pt / codebook_last.pt / codebook_last.npy / ema_count_last.npy")
    if writer is not None:
        writer.close()
    log_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
