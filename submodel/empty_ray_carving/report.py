"""Build a portable, filterable report and verify sweep aggregates."""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def load(file):
    with file.open(newline="") as f:
        return [{k:v if k in ("case","pool") else float(v) for k,v in r.items()}
                for r in csv.DictReader(f)]


folder = Path(sys.argv[1])
cases = load(folder/"cases.csv")
summary = load(folder/"summary.csv")
assert len(cases)==1950 and len(summary)==390
def key(r):
    return r["resolution"],r["pool"],r["views"],r["threshold"]


for r in cases:
    assert sum(r[c] for c in ("tp","fp","fn","tn"))==256**3
    assert abs(r["recall"]+r["tissue_error"]-1)<1e-10
    assert r["fn_strict"]<=r["fn"]
    assert 0<=r["depth_reduction"]<=1
    assert abs(r["hits"]*(1-r["empty_in_box"])-r["candidates"])<1e-6
for r in summary:
    rows = [x for x in cases if key(x)==key(r)]
    assert len(rows)==len(set(x["case"] for x in rows))==10
    fn = {"mean":np.mean,"variance":np.var}[r["case"]]
    for c in list(cases[0])[6:]:
        assert np.isclose(r[c],fn([x[c] for x in rows]),atol=1e-18)
template = Path(__file__).with_name("report.html").read_text(encoding="utf8")
(folder/"index.html").write_text(template.replace("/*DATA*/",json.dumps(summary)),encoding="utf8")
print("Verified",len(cases),"cases/configurations and",len(summary),"summary rows")
