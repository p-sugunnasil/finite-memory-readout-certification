"""Regenerate all five synthetic laws and the independent geometric checks from seeds."""
import csv
import itertools
import json
import sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"source/geometry"))
import model


def main():
    with (ROOT/"data/archived/geometry/case_results.csv").open(encoding="utf8",newline="") as f:
        ref={(r["case_id"],r["method"]):r for r in csv.DictReader(f) if r["kind"]=="synthetic"}
    worst=0.; count=0
    for fi,name in enumerate(model.FAMILIES):
        for d,r,n,rep in itertools.product((6,12),(1,2),(64,256,2048),range(20)):
            key=[20261123,3,fi,d,r,n,rep]
            case="-".join(map(str,key))
            sample,h,plane,phi,gap=model.synthetic(np.random.default_rng(key),name,d,r,n)
            result=model.measure(sample,h,plane,phi,gap,dict(panel=name,kind="synthetic",rep=rep,case_id=case))
            for row in result:
                record=ref[(case,row["method"])]
                for field in ("new_loss","old_distortion","bound"):
                    error=abs(float(row[field])-float(record[field]))
                    if error>1e-8: raise ValueError(f"{case} {row['method']} {field}: {error}")
                    worst=max(worst,error)
                for field in ("fallback","violation","subspace_covered"):
                    if row[field]!=int(record[field]): raise ValueError(case+" "+field)
                count+=1
    checks=model.checks(np.random.default_rng(91745))
    eligible=[x for x in checks if x["independent_optimum"] is not None]
    if count!=6000 or len(ref)!=6000 or len(checks)!=54 or len(eligible)!=12: raise ValueError("Scientific coverage")
    print(json.dumps(dict(scientific_policy_records=count,independent_oracle_problems=len(eligible),geometry_checks=len(checks),
                          max_policy_error=worst,max_oracle_error=max(abs(v["predicted"]-v["independent_optimum"]) for v in eligible))))
if __name__=="__main__":
    with threadpool_limits(1): main()

