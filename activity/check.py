"""Independent checks from archived grid files. Run run.py to rebuild the inputs.

Audits selection on calibration counts and adaptation CE only, including identities
and ties. Every task is retained. Uniform window sampling targets a fixed old frame,
not a temporal forecast. See design.md for role isolation and the fixed grid.
"""
from pathlib import Path
from functools import lru_cache
from math import comb,exp
import hashlib,json,argparse
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
REF=HERE.parent/"data/archived/activity"
N=2286
SIZES=(256,512,1024)
FAMILIES=(16,100,1000,10000)
RULES=("single","ordered","psi","replay","bonferroni","binomial","iid_hoeffding","finite_hoeffding","unrestricted")

def check(x,why):
    if not x:
        raise ValueError(why)
@lru_cache(None)
def acceptable(m,k,kind,j):
    t=(N-m)//20+k+1
    if kind=="hg":
        count=sum(comb(t,i)*comb(N-t,m-i) for i in range(k+1))
        return 20*j*count<=comb(N,m)
    if kind=="binomial":
        return 20*sum(comb(m,i)*19**(m-i) for i in range(k+1))<=20**m
    check(kind in ("iid_hoeffding","finite_hoeffding"),"unknown tail")
    rate=t/N if kind=="finite_hoeffding" else .05
    return exp(-2*m*max(rate-k/m,0)**2)<=.05

def audit(folder):
    def load(name):
        d=pd.read_csv(folder/(name+".csv"),float_precision="round_trip")
        check(not d.isna().any().any() and np.isfinite(d.select_dtypes("number").to_numpy()).all(),name)
        return d
    roles=json.loads((folder/"roles.json").read_text())
    ids=sum([a["people"] for a in roles.values()],[])
    check(sorted(ids)==list(range(1,31)) and sum(a["windows"]for a in roles.values())==10299,"subject roles")
    check(roles["old"]["windows"]==N and roles["target"]["windows"]==1746,"frame sizes")
    with np.load(folder/"state.npz",allow_pickle=False)as z:
        c,l,q=z["c"],z["planes"],z["q"]
        check(all(np.isfinite(z[n]).all() for n in z.files),"non-finite model state")
        check(c.shape==(6,256) and l.shape==(8,256,2) and q.shape==(256,4),"frame shapes")
        check(np.allclose(l.transpose(0,2,1)@l,np.eye(2),rtol=0,atol=1e-10),"orthogonality")
        check(np.max(abs(q.T@l[1::2]))<1e-9 and np.allclose(q.T@q,np.eye(4)),"projected planes")
    perm=np.load(folder/"permutation.npy",allow_pickle=False)
    check(np.array_equal(np.random.default_rng(42062).permutation(N),perm),"permutation")
    g,rows,res=load("grid"),load("choices"),load("results")
    check(np.array_equal(g.id,np.arange(10001)) and g.angle.iat[0]==0,"grid keys")
    check(np.array_equal(g.plane.to_numpy()[1:],np.tile(np.arange(8),1250)) and
          len(np.unique(g.angle))==1251,"angle schedule")
    check(np.all(g.psi+1e-11>=g.exact) and np.all(g.exact>=0),"operator bounds")
    width=np.linalg.norm(c@l,ord=2,axis=(1,2))
    expected=2*np.sin(g.angle.to_numpy()[1:]/2)*width[g.plane.to_numpy()[1:]]
    check(np.max(abs(expected-g.exact.to_numpy()[1:]))<1e-10,"exact caps")
    keys=["m","J","rule"]
    check(len(rows)==len(res)==108 and not rows.duplicated(keys).any(),"complete comparisons")
    pd.testing.assert_frame_equal(res[rows.columns],rows)
    for m in SIZES:
        lock=load(f"selection_{m}")
        pd.testing.assert_frame_equal(rows[rows.m==m][lock.columns].reset_index(drop=True),lock)
        check((g[f"replay{m}"]<=g[f"exact{m}"]).all() and
              (g[f"exact{m}"]<=g[f"psi{m}"]).all() and
              (g[f"psi{m}"]<=m).all() and g[f"replay{m}"].min()>=0,"containment")
        for j in FAMILIES:
            d=rows[(rows.m==m)&(rows.J==j)].set_index("rule")
            check(set(d.index)==set(RULES),"rule list")
            for rule in RULES:
                rec=d.loc[rule]
                k=int(rec.cutoff)
                if rule=="unrestricted":
                    check(k==m,"unrestricted")
                else:
                    tail=rule if rule in ["binomial","finite_hoeffding","iid_hoeffding"] else "hg"
                    tests=j if rule in ("bonferroni","replay") else 1
                    check(-1<=k<m and (k<0 or acceptable(m,k,tail,tests)) and
                          not acceptable(m,k+1,tail,tests),"tail boundary")
                col=(rule if rule in ("psi","replay")else "exact")+str(m)
                ok=g.loc[(g.id<=j)&((g.id==0)|(g[col]<=k))]
                check(ok.loss.idxmin()==rec.id and len(ok)==rec.feasible+1 and
                      abs(ok.angle.max()-rec.maximum)<1e-11,"selection")
                check(abs(g.angle.iat[int(rec.id)]-rec.angle)<1e-12,"selected step")
    check(np.allclose(res.disagreement,res.flips*100/(N-res.m)) and
          np.array_equal(res.violation,res.flips>((N-res.m)//20)),"complement fractions")
    panel=load("target")
    check(not panel.duplicated(["id","person"]).any(),"person outcomes")
    people=panel[panel.person!=-1].copy()
    for name in ["accuracy","gain_pp","ce_drop"]:
        people[name]=people[name]*people.n
    byid=people.groupby("id")[["accuracy","gain_pp","ce_drop","n"]].sum()
    for name in ["accuracy","gain_pp","ce_drop"]:
        check(np.allclose((byid[name]/byid.n).loc[res.id],res[name],atol=1.e-10,rtol=0),"weighted outcomes")
    sim=load("repetitions")
    check(np.array_equal(sim.rep,np.arange(200)) and np.array_equal(sim.violation,sim.flips>88)
          and not (sim.violation&~sim.crossing).any(),"split repetitions")
    print("Verified five disjoint roles, 10,000 proposals, 108 decisions and 200 repeated draws.")
    return res
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare",type=Path)
    args=parser.parse_args()
    original=audit(REF)
    print(original.query("m==512 and J==10000")[["rule","cutoff","feasible","angle","flips","gain_pp"]].to_string(index=False))
    if args.compare:
        audit(args.compare)
        for item in REF.glob("*.csv"):
            a=pd.read_csv(item)
            b=pd.read_csv(args.compare/item.name)
            pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=1.e-7,atol=1.e-9)
        print("Full tables agree.")
