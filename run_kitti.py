"""Real-data odometry benchmark, without downloading or redistributing KITTI."""
import argparse,json
from pathlib import Path
import numpy as np
from reconstruction.kitti import load
from reconstruction.odometry import estimate
from reconstruction.graph import optimize
from reconstruction.geometry import apply
from reconstruct import voxelize

def run(root,sequence,out,limit=30,backend="scipy"):
    scans,times,truth=load(root,sequence,limit)
    scans=[voxelize(p,.25) for p in scans]
    initial,edges,diagnostics=estimate(scans)
    if backend=="gtsam":
        from reconstruction.gtsam_backend import optimize_gtsam
        refined,graph=optimize_gtsam(initial,edges)
    else: refined,graph=optimize(initial,edges)
    poses=np.stack(refined)
    def ate(p): return float(np.sqrt(np.mean(np.sum((np.stack(p)[:,:3,3]-truth[:,:3,3])**2,axis=1))))
    report={"sequence":sequence,"frames":len(scans),"backend":backend,"initial_ate_m":None if truth is None else ate(initial),"refined_ate_m":None if truth is None else ate(refined),"graph":graph,"registration":diagnostics,"limitations":["raw dynamic returns","no deskewing","local scan matching","not an official KITTI benchmark"]}
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"kitti_map.npz",poses=poses,timestamps=times,points=voxelize(np.concatenate([apply(T,p) for T,p in zip(poses,scans)]),.2))
    (out/"report.json").write_text(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--sequence",default="00");p.add_argument("--out",default="outputs/kitti");p.add_argument("--limit",type=int,default=30);p.add_argument("--backend",choices=["scipy","gtsam"],default="scipy");a=p.parse_args()
    print(json.dumps(run(a.root,a.sequence,a.out,a.limit,a.backend),indent=2))
