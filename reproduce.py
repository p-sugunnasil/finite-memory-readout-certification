"""Reconstruct the paper's empirical tables and ablations from archived observations."""
import argparse
import hashlib
import itertools
import subprocess
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/archived"
sys.path.insert(0, str(ROOT / "source"))
from report_neural import summarize


def require(ok, issue):
    if not ok: raise ValueError(issue)


def check_release():
    signed=json.loads((ROOT/"SHA256SUMS.json").read_text(encoding="utf8"))
    for name,h in signed.items():
        p=ROOT/name
        require(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==h,
                "Missing or changed release file: "+name)


def save(df,name,out):
    df.to_csv(out/name,index=False,float_format="%.12g")


def geometry(out):
    rows=pd.read_csv(DATA/"geometry/case_results.csv")
    grid=[]
    for name in ("dense","axis","mixture","weak","isotropic","uci-gas-drift","uci-beijing-air"):
        dims=(12,) if name=="uci-gas-drift" else (7,) if name=="uci-beijing-air" else (6,12)
        grid.extend(itertools.product([name],dims,(1,2),(64,256,2048),range(20),("plugin","sharp","oracle","norm_slack","full_ball")))
    columns=["panel","d","rank","n","rep","method"]
    require(set(rows[columns].itertuples(index=False,name=None))==set(grid) and len(rows)==7200,"Geometry factorial")
    require(np.array_equal(rows.violation,(rows.old_distortion>.05+1e-9).astype(int)),"Recorded physical violations")
    w=rows.pivot(index="case_id",columns="method",values="new_loss")
    s=rows.query("method=='sharp'").copy().set_index("case_id",verify_integrity=True)
    s["gain"]=w.norm_slack-w.sharp
    s["plugin_failure"]=rows.query("method=='plugin'").set_index("case_id").violation
    s["resolved"]=1-s.fallback
    tab=s.groupby("panel").agg(cases=("rank","size"),fallback=("fallback","sum"),sharp_fail=("violation","sum"),
                               plugin_fail=("plugin_failure","sum"),gain=("gain","mean")).reset_index()
    save(tab,"table1_geometry.csv",out)
    save(s.groupby(["panel","n"],as_index=False).agg(fraction_resolved=("resolved","mean"),mean_loss_gain=("gain","mean")),"figure1_points.csv",out)
    real=s.loc[s.kind=="real"].groupby(["panel","rank","n"],as_index=False).agg(bank_gap=("lambda_gap","first"),resolved=("resolved","sum"))
    save(real,"table2_real_gaps.csv",out)
    checks=pd.read_csv(DATA/"geometry/geometry_checks.csv")
    valid=checks.dropna(subset=["independent_optimum"])
    require(len(checks)==54 and len(valid)==12 and (valid.converged_starts==8).all(),"Independent optimization grid")
    witness=float((checks.predicted-checks.attained).abs().max()); numerical=float((valid.predicted-valid.independent_optimum).abs().max())
    require(witness<2e-14 and numerical<2e-11,"Constructive and independent reference")
    ra=pd.read_csv(DATA/"rank_aware/case_results.csv").set_index("case_id",verify_integrity=True).sort_index()
    require(ra.index.equals(w.index) and np.allclose(ra.sharp_loss,w.sharp,atol=1e-12,rtol=0),"Post hoc comparator's archived cases")
    wins=(ra.rank_aware_norm_loss-ra.sharp_loss)>1e-9
    save(ra.assign(sharp_win=wins).groupby(["rank","panel"],as_index=False).agg(cases=("sharp_win","size"),wins=("sharp_win","sum")),"rank_aware_strata.csv",out)
    endpoints=[len(s),int(s.violation.sum()),int(s.subspace_covered.sum()),int(s.plugin_failure.sum()),int(s.fallback.sum()),int((s.gain>1e-9).sum()),int(wins.sum())]
    require(endpoints==[1440,0,1440,602,740,646,633],"Main theorem experiment or comparator no longer reproduces")
    return {"case_counts":dict(zip(("cases","sharp_fail","covered","plugin_fail","fallback","sharp_over_slack","sharp_over_rank_aware"),endpoints)),
            "oracle_checks":len(valid),"max_witness_discrepancy":witness,"max_oracle_discrepancy":numerical}


def fixed(out):
    t=pd.read_csv(DATA/"fixed_head/case_results.csv")
    groups=t.groupby(["panel","method"])
    require(len(t)==960 and t.case_id.nunique()==240 and len(groups)==8 and (groups.size()==120).all(),"Fixed-head trial membership")
    require(not t.duplicated(["case_id","method"]).any(),"Repeated fixed-head score")
    for key,n in (("uci-gas-drift",161),("uci-beijing-air",25351)):
        require((t.loc[t.panel==key,"cohort_size"]==n).all(),"Cohort sizes")
    require(np.allclose(t.disagreement,t.changed_predictions/t.cohort_size,rtol=0,atol=1e-14),"Disagreement counts")
    require(np.allclose(t.accuracy_after,t.correct_after/t.cohort_size,rtol=0,atol=1e-14),"Correct predictions")
    t["accuracy_pct"]=100*t.correct_after/t.cohort_size
    t["changed_pct"]=100*t.changed_predictions/t.cohort_size
    t["delta_pp"]=t.accuracy_pct-100*t.accuracy_before
    t["score_cap_pct"]=100*t.score_based_disagreement_bound
    table=groups[["accuracy_pct","changed_pct","delta_pp","mean_squared_logit_change","score_cap_pct"]].mean().reset_index()
    save(table,"table4_fixed_heads.csv",out)
    cert=t.loc[(t.certificate_evaluated==1)]
    require(len(cert)==480 and (cert.certificate_disagreement_bound==1).all(),"Certification vacuity")
    sharp=table[table.method=="sharp"].set_index("panel")
    require(np.allclose(sharp.loc[["uci-gas-drift","uci-beijing-air"],"changed_pct"],[37.20,11.17],atol=.005,rtol=0),"Published changes")
    return {"cases":240,"rows":len(t),"vacuous_bounds":len(cert),"sharp_disagreement_pct":sharp.changed_pct.to_dict()}


def learned(out):
    folder=DATA/"mnist"
    summarize(folder,out)
    s=pd.read_csv(folder/"selected.csv")
    grid=pd.read_csv(folder/"candidate_grid.csv")
    meaningful=(s.is_nonidentity.eq(1)&(s.new_ce_improvement>1e-12)&s.observed_budget_violation.eq(0)).astype(int)
    useful=meaningful.groupby([s.policy,s.budget]).sum()
    learn=s.groupby(["policy","budget"],as_index=False).agg(delta_accuracy_pp=("new_accuracy_gain_pp","mean"),max_old_disagreement=("old_fraction_changed","max"),violations=("observed_budget_violation","sum"))
    learn=learn.merge(useful.rename("useful").reset_index(),on=["policy","budget"])
    save(learn,"table3_mnist.csv",out)
    net=json.loads((folder/"networks.json").read_text(encoding="utf8"))
    require(len(net)==3 and all(n["memory"]["fallback"] for n in net),"Learned eigengaps")
    require(len(grid)==204 and len(s)==168 and (useful["sharp"].values==[4,12]).all(),"Primary MNIST counts")
    for method,want in (("sharp",[.20208333333333237,.99375]),("replay",[2.0666666667,2.3875])):
        scores=learn[learn.policy==method].sort_values("budget")
        require(np.allclose(scores.delta_accuracy_pp,want,rtol=0,atol=1e-8),method+" accuracy")
    require(s.loc[s.policy=="unrestricted","old_fraction_changed"].max()==.0375,"Unrestricted comparison")
    return {"candidate_rows":204,"policy_decisions":168,"nonidentity_improving_sharp_5_and_10_percent":list(map(int,useful["sharp"].values)),
            "unresolved_readout_sketches":3,"upper_bounds_recomputed":960,"worst_unrestricted_disagreement":.0375}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"reproduced")
    args=p.parse_args()
    check_release()
    out=args.out.resolve()
    if out.is_relative_to(ROOT) and out!=ROOT/"reproduced":
        raise ValueError("Use reproduced/ or an output outside the package")
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise FileExistsError("Use an empty output directory")
    report={"geometry":geometry(out),"fourth_period":fixed(out),"neural":learned(out)}
    new_out=out/"matched_information"
    source=DATA/"matched_information"
    subprocess.run([sys.executable,"-I",str(ROOT/"source/same_information.py"),"--archive",str(DATA/"mnist"),
                    "--features",str(source/"compressed_summaries.npz"),"--out",str(new_out)],check=True)
    for filename in ("candidate_bounds.csv","selections.csv","summary.csv"):
        current=pd.read_csv(new_out/filename)
        frozen=pd.read_csv(source/filename)
        pd.testing.assert_frame_equal(current,frozen,check_exact=False,atol=2e-10,rtol=1e-9)
    report["retrospective_same_information"]={"additional_selections":48,"candidate_rows":204,
            "conditional_status":"Descriptive. The two new event types were selected after the original calibration split and outcomes were known."}
    text=json.dumps(report,indent=2,allow_nan=False)
    (out/"summary.json").write_text(text+"\n",encoding="utf8")
    print(text)

if __name__=="__main__": main()

