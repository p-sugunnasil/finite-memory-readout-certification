"""Plot held-out utility relative to identity and old disagreement in matched tasks."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
STYLE={
 "sharp":("#3776a6","o","Sharp geometry"),
 "spectral":("#6a50a7","^","Exact head norm"),
 "pairwise":("#cc6b21","s","Pairwise margin"),
 "replay":("#167a65","D","Direct replay"),
 "unrestricted":("#5b5c62","x","Unrestricted")}
def draw(source,target):
    with source.open(encoding="utf8",newline="") as f: rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(2,2,figsize=(6.1,4.15),sharex=True,sharey="row")
    offsets=np.linspace(-.23,.23,len(STYLE))
    for j,(budget,threshold) in enumerate(((.05,5),(.1,10))):
        axes[0,j].set_title(f"{threshold}% old-disagreement budget",fontsize=9)
        for i,(key,(color,symbol,label)) in enumerate(STYLE.items()):
            for t,shift in enumerate((-45,-25,25,45)):
                matched=[r for r in rows if float(r["budget"])==budget and int(r["shift"])==shift and r["policy"]==key]
                if len(matched)!=3: raise ValueError("Incomplete matched cell")
                for y,field in enumerate(("new_accuracy_gain_pp","old_fraction_changed")):
                    a=np.array([float(r[field])*(100 if y else 1) for r in matched])
                    xx=t+offsets[i]
                    axes[y,j].vlines(xx,a.min(),a.max(),color=color,lw=1.05,alpha=.8)
                    axes[y,j].plot(xx,a.mean(),symbol,color=color,ms=3.9,
                                   label=label if (t==0 and j==0 and y==0) else None,zorder=3)
        axes[1,j].axhline(threshold,color="#424242",ls="--",lw=.9)
        axes[0,j].axhline(0,color="#777",lw=.8)
        for ax in axes[:,j]:
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",linestyle=":",lw=.6,alpha=.55)
            ax.tick_params(labelsize=8)
            ax.set_axisbelow(True)
        axes[1,j].set_xticks(range(4),["−45°","−25°","+25°","+45°"])
        axes[1,j].set_xlabel("Shift of held-out images",fontsize=8.5)
    axes[0,0].set_ylabel("New accuracy gain (pp)",fontsize=8.5)
    axes[1,0].set_ylabel("Old decisions changed (%)",fontsize=8.5)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=3,
               bbox_to_anchor=(.5,-.005),frameon=False,fontsize=7.8,
               columnspacing=1.2,handletextpad=.2)
    fig.subplots_adjust(left=.12,right=.985,top=.92,bottom=.22,wspace=.14,hspace=.18)
    fig.savefig(target,bbox_inches="tight");plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("target",type=Path)
    args=p.parse_args();draw(args.source,args.target)
