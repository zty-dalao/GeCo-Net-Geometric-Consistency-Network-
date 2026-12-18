"""Run experiments in numeric order; see README.md for the evaluation protocol."""
import argparse
import csv
import json
import math
import traceback
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from .bench import bench
from .fit import fit,sample,physical

ROOT = Path(__file__).resolve().parents[2]
SHAPES = ['iso','axis','free','ratio5','ratio10']
INITS = ['grid','random','density','gradient','mixed']


def experiments(a):
    base = (a.count,'ratio5','grid',[256])
    for i,shape in enumerate(SHAPES,1):
        yield 2,'S'+str(i), (a.count,shape,'grid',[256])
    for i,init in enumerate(INITS,1):
        yield 3,'I'+str(i),(a.count,'ratio5',init,[256])
    for i in range(6):
        yield 4,'G'+str(i+1),(32768<<i,*base[1:])
    if a.growth:
        for i in range(1,6):
            yield 4,'A'+str(i+1),(32768<<i,*base[1:])
    for i in range(4):
        yield 5,'M'+str(i+1),(*base[:3],[32,64,128,256][3-i:])


def export(folder,g,out,src,a):
    cloud = g.cpu().numpy()
    p,s,q,amp = cloud[:,:3],cloud[:,3:6],cloud[:,6:10],cloud[:,10]
    np.savez(folder/f'gaussians_{len(g)}.npz', xyz_vox=p,sigma_vox=s,quat_wxyz=q,
             peak_mu=amp*a.data_range,mode='additive',data_range=a.data_range,
             spacing_xyz=src.GetSpacing(),origin_xyz=src.GetOrigin(),direction=src.GetDirection(),
             backend='r2')
    img=sitk.GetImageFromArray(out.cpu().numpy()*a.data_range)
    img.CopyInformation(src)
    sitk.WriteImage(img,str(folder/'recon.nii.gz'))


def summary(folder,rows):
    with (folder/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    settings=json.loads((folder/'args.json').read_text())
    lines=['# Dental CT Gaussian fitting', '', f"{settings['split'] or settings['case']} | {settings['gpu']} | {settings['steps']} steps per fit | smoke={settings['smoke']}", '',
           'Experiment 1 compares dense and support-matched reference errors. Experiments 2–5 evaluate the full 256³ volume. See README.md for metric definitions.', '']
    for group in sorted(set(r['group'] for r in rows)):
        fields='variant status count forward_ms backward_ms extra_mib output_rel xyz_rel scale_rel rotation_rel density_rel matched_output_rel matched_grad_max' if group==1 else 'variant status count shape init levels psnr ssim mae_mu gradient mass_error train_sec peak_mib'
        cols=['case']+fields.split()
        lines += [f'## Experiment {group}','','| '+' | '.join(cols)+' |','|'+'---|'*len(cols)]
        for row in rows:
            if row['group']==group:
                lines.append('| '+' | '.join(f'{row[k]:.6g}' if isinstance(row.get(k),float) else str(row.get(k,'-')) for k in cols)+' |')
        lines.append('')
    (folder/'report.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'dataset/dental/syn_data')
    selection=p.add_mutually_exclusive_group()
    selection.add_argument('--case',help='one Dental ID (default X2334847)')
    selection.add_argument('--split',choices=['train','val','test'])
    p.add_argument('--limit',type=int,help='use first N patients of --split')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--groups',type=int,nargs='+',choices=range(1,6),default=[1,2,3,4,5])
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--smoke',action='store_true',help='4 optimizer steps per variant, small benchmark')
    p.add_argument('--count',type=int,default=65536)
    p.add_argument('--lr',type=float,default=.02)
    p.add_argument('--grad',type=float,default=0.,help='L1 gradient loss weight added to MSE')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--data-range',type=float,default=.09009)
    p.add_argument('--save',action='store_true',help='save every fitted cloud and reconstruction')
    p.add_argument('--growth',action='store_true',help='append residual-driven growth arms after fixed G1-G6')
    p.add_argument('--only',nargs='+',help='restrict fitting to selected IDs, e.g. G3 M4')
    a=p.parse_args()
    if a.smoke:
        a.steps=6 if a.growth else 4
    if a.growth and a.steps<6:
        p.error('growth requires at least 6 steps')
    if a.only and not set(a.only).issubset({v for group,v,_ in experiments(a) if group in a.groups}):
        p.error('unknown variant or variant outside selected groups')
    if not 0<a.count<=256**3 or min(a.lr,a.data_range)<=0 or a.grad<0 or a.steps<(4 if 5 in a.groups else 1):
        p.error('invalid count, learning rate, range, gradient weight or steps')
    if a.limit is not None and (not a.split or a.limit<1):
        p.error('--limit requires --split and a positive number')
    if a.split:
        cases=json.loads((ROOT/'data/dataset_split/dental_split.json').read_text())[a.split][:a.limit]
    else:
        a.case=a.case or 'X2334847'
        cases=[a.case]
    if not cases or len(set(cases))!=len(cases):
        p.error('empty or duplicate case selection')
    missing=[c for c in cases if not (a.data/c/'gt_volume.nii.gz').is_file()]
    if missing:
        p.error(f'missing gt_volume.nii.gz for {missing}')
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'args.json').write_text(json.dumps(dict(vars(a),cases=cases,gpu=torch.cuda.get_device_name(),torch=torch.__version__),indent=2,default=str))
    rows=[]
    for i,case in enumerate(cases,1):
        print(f'[{i}/{len(cases)}] {case}',flush=True)
        run_case(a,case,rows)
        if a.split:
            summary(a.out,rows)
    print((a.out/'report.md').resolve(),flush=True)
    if any(r['status']!='ok' for r in rows):
        raise SystemExit(1)


def run_case(a,case,rows):
    src=sitk.ReadImage(str(a.data/case/'gt_volume.nii.gz'))
    arr=sitk.GetArrayFromImage(src).astype(np.float32)
    if arr.shape!=(256,)*3 or not np.isfinite(arr).all() or arr.min()<0:
        raise ValueError('Expected 256^3 nonnegative Dental attenuation')
    gt=torch.from_numpy(arr).cuda()/a.data_range
    def write(row):
        row['case']=case
        if not all(math.isfinite(v) for v in row.values() if isinstance(v,float)):
            raise FloatingPointError(str(row))
        row.setdefault('status','ok')
        rows.append(row)
        if not a.split:
            summary(a.out,rows)
        print(row,flush=True)
    if 1 in a.groups:
        torch.manual_seed(a.seed)
        n,m,reps=(32,256,3) if a.smoke else (32,1024,10)
        low=F.avg_pool3d(gt[None,None],256//n)[0,0]
        x=sample(low,m,'grid')
        x[:,3:6]=torch.empty_like(x[:,3:6]).uniform_(math.log(.65),math.log(1.2))
        x[:,6:10]=torch.randn_like(x[:,6:10])
        bench(low,physical(x,'free'),reps,write)
    for group,variant,spec in experiments(a):
        if group not in a.groups or (a.only and variant not in a.only):
            continue
        count,shape,init,levels=spec
        row=dict(group=group,variant=variant,count=count,shape=shape,init=init,
                 levels='-'.join(map(str,levels)),steps=a.steps)
        try:
            g,out,report,losses=fit(gt,a,*spec,grow=variant.startswith('A'))
            if len(g)!=count:
                raise ValueError('unexpected final count')
            folder=a.out/variant/case
            folder.mkdir(parents=True)
            (folder/'loss.json').write_text(json.dumps(losses))
            if a.save:
                export(folder,g,out,src,a)
            del g,out
            write(dict(row,**report))
        except Exception as exc:
            traceback.print_exc()
            write(dict(row,status='failed',error=str(exc)))
            torch.cuda.empty_cache()


if __name__=='__main__':
    main()

