"""Read-only server check: python -m submodel.vqae.preflight --datadir ..."""
import argparse
import json
from pathlib import Path
import torch
import numpy as np
import SimpleITK as sitk
from PIL import __version__ as pillow_version


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datadir', default='dataset/dental/syn_data')
    p.add_argument('--split-json', default='data/dataset_split/dental_split.json')
    p.add_argument('--patch', type=int, default=128)
    args = p.parse_args()
    if args.patch < 8 or args.patch % 4:
        raise ValueError('patch must be >=8 and divisible by 4')
    splits = json.loads(Path(args.split_json).read_text(encoding='utf-8'))
    print(f'torch={torch.__version__}, numpy={np.__version__}, Pillow={pillow_version}, SimpleITK={sitk.Version_VersionString()}')
    print(f'CUDA available={torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'GPU={torch.cuda.get_device_name()}, VRAM={torch.cuda.get_device_properties(0).total_memory/2**30:.2f} GiB')
    errors, sizes = [], set()
    for name in ('train','val','test'):
        cases = splits.get(name, [])
        if not cases:
            errors.append(f'{name}: empty/missing split')
        if len(cases) != len(set(cases)):
            errors.append(f'{name}: duplicate patient IDs')
        print(f'{name}: {len(cases)} patients')
        for case in cases:
            path = Path(args.datadir) / case / 'gt_volume.nii.gz'
            try:
                reader = sitk.ImageFileReader()
                reader.SetFileName(str(path))
                reader.ReadImageInformation()
                shape = reader.GetSize()
                if reader.GetDimension() != 3 or min(shape) < args.patch:
                    errors.append(f'{case}: incompatible shape {shape}')
                sizes.add(tuple(shape))
            except RuntimeError as exc:
                errors.append(f'{case}: {str(exc).splitlines()[-1]}')
    for a,b in [('train','val'),('train','test'),('val','test')]:
        overlap = set(splits.get(a,[])) & set(splits.get(b,[]))
        if overlap:
            errors.append(f'{a}/{b} overlap: {sorted(overlap)}')
    print(f'volume shapes={sorted(sizes)}')
    if errors:
        raise SystemExit('\n'.join(errors))
    print('PASS: split lists and NIfTI headers checked; this does not verify intensity units or model convergence.')


if __name__ == '__main__':
    main()
