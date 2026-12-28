#!/usr/bin/env python3
"""Paired CPU-only staging benchmark against an explicitly supplied baseline binary."""
import argparse
import json
from pathlib import Path
import statistics
import benchmark_cambi_cpu as b
import test_cambi_numeric as ref

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline",type=Path,required=True)
    ap.add_argument("--candidate",type=Path,default=b.ROOT/"build/cpu/pixvqa")
    ap.add_argument("--fixtures",type=Path,default=b.ROOT/"reports/cambi_hd_uhd")
    ap.add_argument("--output",type=Path,default=b.ROOT/"reports/cambi_perf/cpu-staging-ab.json")
    ap.add_argument("--repeats",type=int,default=5)
    a=ap.parse_args()
    if not 1<=a.repeats<=10: ap.error("repeats must be 1-10")
    rows=[]
    for case in json.loads((a.fixtures/"manifest.json").read_text())["cases"]:
        expected=case["oracle_scores"],[case["oracle_pools"][k] for k in ref.POOLS]
        for mode in ("sync","async"):
            by={"baseline":[],"luma-only":[]}
            for j in range(a.repeats):
                for label in (tuple(by) if j%2==0 else tuple(reversed(by))):
                    ref.PIX=(a.baseline if label=="baseline" else a.candidate).resolve()
                    by[label].append(b.profile(a.fixtures/case["raw"],case["width"],case["height"],expected,mode))
            stats={k:{f:statistics.median(float(r["profile"][f].rstrip("ms")) for r in v)
                      for f in ("staging","score" if mode=="sync" else "submit","readout","fps")} for k,v in by.items()}
            rows.append(dict(id=case["id"],mode=mode,stats=stats,rows=by))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(rows,indent=2)+"\n")
    print(a.output)
if __name__=="__main__":
    main()
