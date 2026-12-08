"""Explicit checkpoint selection and weight-only transfer for fine tuning."""
from pathlib import Path

import numpy as np
import torch


def resolve_weights(value):
    """Accept an absolute/cwd path, or a path relative to submodel/vqae."""
    if not value:
        raise ValueError('A trained VQ checkpoint/codebook path is required')
    path = Path(value).expanduser()
    candidates = [path]
    if not path.is_absolute():
        root = Path(__file__).resolve().parents[1] / 'vqae'
        candidates.extend([root / path, root / 'runs' / path])
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError('Weights not found; tried: ' + ', '.join(map(str, candidates)))


def read_weights(path):
    path = resolve_weights(path)
    if path.suffix.lower() == '.npy':
        return torch.from_numpy(np.load(path, allow_pickle=False)), path
    # Full local training checkpoints also contain optimizer/RNG metadata.
    return torch.load(path, map_location='cpu', weights_only=False), path


def state_dict_of(payload):
    if not isinstance(payload, dict):
        raise ValueError('Expected a state_dict or a full training checkpoint')
    for key in ('G_render', 'model', 'state_dict', 'encoder'):
        if isinstance(payload.get(key), dict):
            payload = payload[key]
            break
    return {k.removeprefix('module.'): v for k, v in payload.items()
            if isinstance(v, torch.Tensor)}


def component_state(payload, prefixes):
    state = state_dict_of(payload)
    for prefix in prefixes:
        selected = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if selected:
            return selected
    return state


def codebook_tensor(payload):
    if isinstance(payload, torch.Tensor):
        book = payload
    elif isinstance(payload, dict) and isinstance(payload.get('codebook'), torch.Tensor):
        book = payload['codebook']
    else:
        state = component_state(payload, ('vq.', 'vq_fusion.quantizer.'))
        book = state.get('codebook')
    if not isinstance(book, torch.Tensor) or book.ndim != 2 or min(book.shape) < 1:
        raise ValueError('Expected a nonempty codebook tensor [K, vq_dim]')
    book = book.detach().float().contiguous()
    if not torch.isfinite(book).all():
        raise ValueError('Codebook contains non-finite values')
    return book


def load_matching_main_weights(model, path):
    """Warm start base layers, never replace the explicitly selected VQ prior.

    This is intentionally separate from strict resume: no old optimizer,
    scheduler or epoch is restored when the architecture has new parameters.
    """
    payload, resolved = read_weights(path)
    incoming = state_dict_of(payload)
    current = model.state_dict()
    matched, skipped = {}, []
    for key, value in incoming.items():
        if key.startswith('vq_fusion.') or '.native_dwt.' in key:
            # Fixed native filters belong to the selected new preset, not the
            # source experiment (which may have used a different wavelet).
            skipped.append(key)
        elif key in current and current[key].shape == value.shape:
            matched[key] = value
        else:
            skipped.append(key)
    if not matched:
        raise ValueError(f'No matching main-model tensors in {resolved}')
    result = model.load_state_dict(matched, strict=False)
    report = {'path': str(resolved), 'loaded': len(matched),
              'missing': list(result.missing_keys), 'skipped': skipped}
    print(f'[init_checkpoint] {resolved}: loaded {len(matched)} tensors; '
          f'missing={len(result.missing_keys)}, skipped={len(skipped)}')
    print('[init_checkpoint] missing:', report['missing'])
    print('[init_checkpoint] skipped:', skipped)
    return report
