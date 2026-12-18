"""Summarize native dental GT values without clipping or resampling."""
import csv
import json
from pathlib import Path
import numpy as np
import SimpleITK as sitk

root = Path(__file__).resolve().parents[2]
out = Path(__file__).resolve().parent / 'runs' / 'gt_distribution'
out.mkdir(parents=True, exist_ok=True)
split = json.loads((root/'data/dataset_split/dental_split.json').read_text())
edges = [0,1e-8,1e-6,1e-4,.001,.005,.01,.015,.02,.025,.03,.04,.05,.06,.08,np.inf]
fine = np.arange(101)/1000
tests = [0,1e-9,1e-8,1e-7,1e-6,1e-5,1e-4,.001,.005,.01,.015,.02,.022,.025,.03,.04,.05,.06,.08]
patients, records = [], []
for group in ['val','test']:
    for name in split[group]:
        a = sitk.GetArrayFromImage(sitk.ReadImage(str(root/'dataset/dental/syn_data'/name/'gt_volume.nii.gz')))
        assert a.shape == (256,)*3 and a.dtype == np.float32 and np.isfinite(a).all()
        x = a.reshape(-1)
        x.sort()
        assert 0 <= x[0] <= x[-1] <= fine[-1]
        def idx(bounds, side='right'):
            return np.searchsorted(x,np.asarray(bounds,dtype=x.dtype),side=side)
        def add(kind,label,count):
            records.append(dict(split=group,patient=name,kind=kind,interval=label,count=int(count),
                                voxels=x.size,percent=100*int(count)/x.size))
        for kind,bounds in [('adaptive',edges),('width_0.001',fine)]:
            cuts = idx(bounds)
            add(kind,'=0',cuts[0])
            for l,h,n in zip(bounds,bounds[1:],np.diff(cuts)):
                add(kind,f'({l:g}, {h:g}]',n)
            assert cuts[-1]==x.size
        for t,lo,hi in zip(tests,idx(tests,'left'),idx(tests)):
            add('exact',f'={t:g}',hi-lo)
            add('cumulative',f'<={t:g}',hi)
        add('nearest_0.001','[0.0005, 0.0015)',np.diff(idx([.0005,.0015],'left'))[0])
        patients.append(dict(split=group,patient=name,voxels=x.size,mean=x.mean(dtype=float),
                             std=x.std(dtype=float),minimum=x[0],maximum=x[-1],
                             **{f'p{q}':x[int(round(q*(x.size-1)/100))] for q in [1,5,10,25,50,75,90,95,99]}))
        print(group,name,flush=True)
assert len({p['patient'] for p in patients})==len(patients)
def write(file,rows):
    with (out/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
summary=[]
for group in ['val','test','all']:
    for kind,label in dict.fromkeys((r['kind'],r['interval']) for r in records):
        subset=[r for r in records if (group=='all' or r['split']==group) and r['kind']==kind and r['interval']==label]
        pct=np.array([r['percent'] for r in subset])
        n=sum(r['count'] for r in subset)
        total=sum(r['voxels'] for r in subset)
        summary.append(dict(split=group,kind=kind,interval=label,cases=len(subset),count=n,voxels=total,
                            percent=n/total*100,patient_std_pp=pct.std(),patient_variance_pp2=pct.var(),
                            min_percent=pct.min(),max_percent=pct.max()))
    for kind in ['adaptive','width_0.001']:
        assert sum(r['count'] for r in summary if r['split']==group and r['kind']==kind)==total
    subset=[p for p in patients if group=='all' or p['split']==group]
    print(group,np.mean([p['mean'] for p in subset]),max(p['maximum'] for p in subset))
write('patients.csv',patients)
write('case_bins.csv',records)
write('summary.csv',summary)
for r in summary:
    if r['split']=='all' and r['kind']=='adaptive':
        print(r['interval'],r['count'],r['percent'])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.spines.top":False,
                     "axes.spines.right":False,"font.size":11})
fig,(left,right)=plt.subplots(1,2,figsize=(13,4.6),gridspec_kw={"width_ratios":[1,2]})
for i,(g,label,color) in enumerate([('val','验证集 10 例','#115593'),('test','测试集 8 例','#c95128')]):
    def values(kind):
        return [r['percent'] for r in summary if r['split']==g and r['kind']==kind]
    left.bar(np.arange(3)+(i-.5)*.36,values('adaptive')[:3],width=.36,color=color)
    right.stairs(values('width_0.001')[2:92],fine[1:92],color=color,label=label,linewidth=2)
left.set_xticks(range(3),['= 0','(0, 1e-8]','(1e-8, 1e-6]'])
left.set_title('零值和极小正值',loc='left')
right.set_title('衰减系数大于 0.001 的分布（每档宽 0.001）',loc='left')
right.legend(frameon=False)
for ax in (left,right):
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.25)
    ax.set_ylabel('占该集合全部体素的比例 (%)')
    ax.set_xlabel('衰减系数 μ')
fig.tight_layout(pad=1.6)
fig.savefig(out/'distribution.png',dpi=175)
