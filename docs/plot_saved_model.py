"""Show archived labelled observations and the stored SVDD support vectors."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
def main():
    d=loadmat(ROOT/"test_data.mat",simplify_cells=True)
    m=loadmat(ROOT/"ocsvm.mat",simplify_cells=True)["ocSVM"]
    p,n=d["positiveData"],d["negativeData"]
    sv=np.asarray(m["supportVector"])*(m["normalizeUB"]-m["normalizeLB"])+m["normalizeLB"]
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,axs=plt.subplots(1,2,figsize=(12,5.3),layout="constrained")
    for a in axs:
        a.scatter(p[:,0],p[:,1],s=8,alpha=.35,c="#247d91",label=f"Normal labels ({len(p):,})")
        a.scatter(n[:,0],n[:,1],s=9,alpha=.35,c="#cf7840",label=f"Anomaly labels ({len(n):,})")
        a.scatter(sv[:,0],sv[:,1],s=24,facecolors="none",edgecolors="#172d43",linewidth=.9,label=f"Stored support vectors ({len(sv)})")
        a.set(xlabel="Temperature",ylabel="Humidity")
    axs[0].set_title("Full archived test range")
    axs[0].legend(frameon=False,loc="best")
    lo=m["normalizeLB"];hi=m["normalizeUB"];pad=.1*(hi-lo)
    axs[1].set(xlim=(lo[0]-pad[0],hi[0]+pad[0]),ylim=(lo[1]-pad[1],hi[1]+pad[1]),title="Detail of training normalization range")
    fig.suptitle("Mahalanobis-kernel SVDD · saved-model inspection",fontsize=19,fontweight="bold",color="#142d42")
    fig.get_layout_engine().set(rect=(0,.06,1,.94))
    fig.text(.5,.018,"Labels and support vectors only; no reconstructed classifier boundary or detection-rate claim.",ha="center",fontsize=10,color="#566979")
    out=ROOT/"docs/images/saved-model-inspection.png";out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=150,bbox_inches="tight")
    print(f"{len(p)} normal labels, {len(n)} anomaly labels, {len(sv)} support vectors")
if __name__=="__main__":main()
