"""Audit the extension, reconstruct the figure and check a fresh replay if supplied."""
from pathlib import Path
import argparse
import json
import math
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
REF=ROOT/"data/archived/stress"
KEY=["seed","shift","digit"]
ID=KEY+["idx"]

def insist(ok,msg):
    if not ok:
        raise ValueError(msg)

def exact(k,r,tests):
    # Compare P(X<=k) <= 1/(40*tests) by exact integer arithmetic.
    n,m=10000,2000
    t=r+k+1
    num=sum(math.comb(t,x)*math.comb(n-t,m-x) for x in range(k+1))
    return num*40*tests<=math.comb(n,m)

def audit(root):
    cut=json.loads((root/"cutoffs.json").read_text())
    for p in [5,10]:
        for rule,tests in (("order",6),("original",960),("replay",2112)):
            k=cut[str(p)][rule]
            insist(exact(k,p*80,tests) and not exact(k+1,p*80,tests),"integer tail")
    grid=pd.read_csv(root/"grid.csv")
    sel=pd.read_csv(root/"choices.csv")
    obs=pd.read_csv(root/"outcomes.csv")
    for df in (grid,sel,obs):
        insist(not df.isna().any().any() and np.isfinite(df.select_dtypes("number").to_numpy()).all(),"invalid data")
    grid=grid.sort_values(ID)
    wanted=pd.MultiIndex.from_product([[3101,3102,3103],[-45,-25,25,45],range(-1,10),range(17)],names=ID)
    insist(pd.MultiIndex.from_frame(grid[ID]).equals(wanted),"incomplete grid")
    rules={("free",0):np.ones(len(grid),dtype=bool)}
    for name in ("plugin","sharp","rank","full"):
        rules[name,0]=grid[name]<=.05
    for p in (5,10):
        c=cut[str(p)]
        rules["margin",p]=grid.k_margin<=c["order"]
        rules["joint",p]=rules["margin",p]&rules["sharp",0]
        rules["replay",p]=grid.k_replay<=c["replay"]
        rules["scalar960",p]=grid.k_margin<=c["original"]
    insist(len(sel)==len(obs)==1716 and not sel.duplicated(KEY+["policy","budget"]).any(),"selection keys")
    for (name,p),mask in rules.items():
        active=grid.loc[mask|(grid.idx==0)]
        best=active.sort_values(["loss","idx"]).drop_duplicates(KEY).set_index(KEY).sort_index()
        saved=sel.loc[(sel.policy==name)&(sel.budget==p)].set_index(KEY).sort_index()
        pd.testing.assert_series_equal(saved.idx,best.idx)
        insist(np.array_equal(saved.feasible,active.groupby(KEY).size()-1),"feasible counts")
    pd.testing.assert_frame_equal(sel,obs[sel.columns])
    pd.testing.assert_frame_equal(obs[grid.columns],sel[ID].merge(grid,on=ID,validate="m:1")[grid.columns])
    insist(np.array_equal(obs.over5,obs.flips>400) and np.array_equal(obs.over10,obs.flips>800),"disagreement flags")
    insist(np.array_equal(obs.coeff_fail,obs.cost>.05+1e-9),"coefficient flags")
    insist(obs.flips.between(0,8000).all() and obs.cost.between(0,2).all(),"outcome ranges")
    insist((obs.loc[obs.idx==0,["flips","ce_gain","acc_gain","cost"]].abs().max()<=1e-10).all(),"identity baseline")
    insist((obs.groupby(ID)[["cost","flips","ce_gain","acc_gain"]].nunique()==1).all().all(),"inconsistent duplicates")
    diag=pd.read_csv(root/"diagnostics.csv")
    ell=np.log(7680.)
    v=diag.oracle_variance.to_numpy()
    g=diag.original_gap.to_numpy()
    bound=lambda n: ell/(3*n)+np.sqrt((ell/(3*n))**2+2*v*ell/n)
    n=diag.oracle_n.to_numpy()
    insist(np.all((2*bound(n)<g)&(2*bound(n-1)>=g)),"oracle boundary")
    insist(np.allclose(bound(8192),diag.oracle_radius,atol=1e-12,rtol=0),"oracle radius")
    probe=obs.loc[obs.digit>=0]
    wide=obs.pivot(index=KEY,columns=["policy","budget"],values="idx")
    print("All 2,244 candidates, 1,716 selections and six integer cutoffs checked.")
    print("Choices different from sharp:",{k:int((wide[k,0]!=wide["sharp",0]).sum())
                                           for k in ("free","plugin","rank","full")})
    print("Different joint/margin choices:",int((wide["joint"]!=wide["margin"]).sum().sum()))
    print(probe.groupby(["policy","budget"])[["coeff_fail","over5","over10"]].sum())
    return probe

def draw(d,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.25))
    ax,bx=axes
    for target in axes:
        target.grid(axis="y",color="#e1e3e8",linewidth=.55)
        target.set_axisbelow(True)
    for policy,level,color,marker,label in (("sharp",0,"#AD4E16","o","Coefficient only"),
              ("replay",5,"#23628B","^","Replay"),("joint",5,"#00735B","s","Joint")):
        t=d.loc[(d.policy==policy)&(d.budget==level)]
        insist(len(t)==120 and (t.cost>0).all() and (t.ce_gain>0).all(),"figure domain")
        ax.scatter(t.cost,100*t.flips/8000,c=color,s=13,marker=marker,alpha=.72,linewidths=0,label=label)
        bx.scatter(100*t.flips/8000,t.ce_gain,c=color,s=13,marker=marker,alpha=.72,linewidths=0)
    ax.set(xscale="log",xlim=(2e-8,.11),ylim=(-1.1,29),xlabel="Realized coefficient cost",ylabel="Old decisions changed (%)")
    ax.axvline(.05,ls=":",color="#353f4a",lw=1.15)
    ax.axhline(5,ls="--",color="#353f4a",lw=1.)
    bx.set(xscale="log",xlim=(.085,36),ylim=(-.1,3.5),xlabel="Old decisions changed (%)",ylabel="Target cross-entropy reduction")
    bx.set_xticks([.1,.5,1,5,10,30],labels=["0.1","0.5","1","5","10","30"])
    bx.axvline(5,ls="--",color="#353f4a",lw=1.)
    ax.set_title("(a) Two protection targets",fontsize=10,loc="left")
    bx.set_title("(b) Transfer after screening",fontsize=10,loc="left")
    fig.legend(loc="lower center",frameon=False,ncol=3,handletextpad=.3)
    fig.tight_layout(rect=(0,.09,1,1),w_pad=1.35)
    fig.savefig(path,bbox_inches="tight",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare",type=Path)
    parser.add_argument("--figure",type=Path)
    args=parser.parse_args()
    data=audit(REF)
    if args.compare:
        audit(args.compare)
        for f in REF.glob("*.csv"):
            a,b=pd.read_csv(f),pd.read_csv(args.compare/f.name)
            pd.testing.assert_frame_equal(a,b,rtol=1e-8,atol=1e-9,check_exact=False)
        print("All regenerated tables agree.")
    if args.figure:
        draw(data,args.figure)
