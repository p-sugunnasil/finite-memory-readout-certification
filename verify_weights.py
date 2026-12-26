"""Recompute all neural scores from published weights and separately obtained original images."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import rotate
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT/"data/archived/mnist"
RAW=ROOT/"Data/mnist/Origin/keras-v1/mnist.npz"


def require(v,what):
    if not v: raise ValueError(what)


def pixels(x,angle):
    if angle:
        x=rotate(x.astype(np.float32),angle,axes=(2,1),reshape=False,order=1,mode="constant",cval=0,prefilter=False)
    return np.ascontiguousarray(x.reshape(-1,14,2,14,2).mean(axis=(2,4),dtype=np.float32).reshape(-1,196)/np.float32(255))


def encode(x,w):
    return np.maximum(np.maximum(x@w["p0"]+w["p3"],0)@w["p1"]+w["p4"],0).astype(np.float64)


def replay():
    require(hashlib.sha256(RAW.read_bytes()).hexdigest()=="731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1","MNIST original SHA-256")
    outcomes=pd.read_csv(ARCHIVE/"candidate_grid.csv")
    require(len(outcomes)==204 and not outcomes.duplicated(["seed","shift","candidate"]).any(),"Candidate inventory")
    with np.load(RAW,allow_pickle=False) as data,np.load(ARCHIVE/"splits.npz",allow_pickle=False) as splits:
        ids,cal,old=(splits[k] for k in ("new_probe","old_pool_cal","old_pool_probe"))
        order=np.random.default_rng(829253).permutation(10000)
        require(np.array_equal(order,np.r_[cal,old]),"Old calibration partition")
        all_ids=np.concatenate([splits[k] for k in ("train","bank","adapt","new_probe","pilot_pool")])
        require(len(np.unique(all_ids))==52000,"Training-release role separation")
        rawnew=data["x_train"][ids]; ny=data["y_train"][ids]; oy=data["y_test"][old]
        new={angle:pixels(rawnew,angle) for angle in (-45,-25,25,45)}
        rawold=pixels(data["x_test"],0)
        checked=0
        for seed in (3101,3102,3103):
            with np.load(ARCHIVE/f"weights_{seed}.npz",allow_pickle=False) as w,np.load(ARCHIVE/f"planes_{seed}.npz",allow_pickle=False) as transforms:
                c=w["p2"].T.astype(float); c-=c.mean(axis=0)
                bias=w["p5"].astype(float);bias-=bias.mean()
                old_h=encode(rawold,w)
                before=np.argmax(old_h@c.T+bias,axis=1)
                shifted={angle:encode(arr,w) for angle,arr in new.items()}
                for r in outcomes[outcomes.seed==seed].itertuples():
                    rotation=transforms[f"shift_{r.shift}_{r.candidate}"]
                    require(hashlib.sha256(rotation.astype("<f8").tobytes()).hexdigest()==r.matrix_sha256,"Rotation fingerprint")
                    end=old_h@(c@rotation).T+bias
                    after=end.argmax(axis=1)
                    scores=shifted[r.shift]@(c@rotation).T+bias
                    ce=np.mean(logsumexp(scores,axis=1)-scores[np.arange(len(ny)),ny])
                    require(abs(ce-r.new_ce)<5e-6,"Shifted cross entropy")
                    for value,want in [(np.sum(after[cal]!=before[cal]),r.k_replay),(np.sum(after[old]!=before[old]),r.old_disagreements),
                                       (np.sum(after[old]==oy),r.old_correct),(np.sum((before[old]==oy)&(after[old]!=oy)),r.old_correct_to_wrong),
                                       (np.sum((before[old]!=oy)&(after[old]==oy)),r.old_wrong_to_correct),(np.sum(scores.argmax(axis=1)==ny),r.new_correct)]:
                        require(int(value)==want,"Held-out integer prediction mismatch")
                    checked+=1
    print(json.dumps({"matched_candidate_records":checked,"old_complement":len(old),"shifted_examples":len(ny)}))

if __name__=="__main__":
    with threadpool_limits(1): replay()

