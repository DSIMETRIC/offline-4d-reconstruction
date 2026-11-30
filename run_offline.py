"""End-to-end synthetic research demonstration for phases 2–4."""
import argparse,json
from pathlib import Path
import numpy as np
from reconstruction.geometry import pose,apply
from reconstruction.calibration import calibrate_correspondences,load_sequence
from reconstruction.odometry import estimate
from reconstruction.graph import optimize
from reconstruction.dynamic import proposals,Tracker

def run(out,seed=8):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    world=rng.uniform([-6,-5,-1],[6,5,3],(1600,3))
    # A separately acquired static reference is assumed for motion proposals.
    background=world+rng.normal(0,.01,world.shape)
    extrinsic=pose(np.array([.2,-.1,.15,.01,.02,-.03]))
    target=rng.normal(size=(30,3))
    cal=calibrate_correspondences(apply(np.linalg.inv(extrinsic),target),target)
    scans=[]; full=[]; truth=[]
    for i in range(13):
        a=2*np.pi*i/12
        T=pose(np.array([.6*np.sin(a),.6*(1-np.cos(a)),0,0,0,.03*np.sin(a)]))
        truth.append(T)
        mask=(np.linalg.norm(world-T[:3,3],axis=1)<6.5)
        static=world[mask]
        # Actors lie in an observed, known-empty region outside the static cloud.
        actor1=rng.normal([7.5,-2+.3*i,.5],.08,(35,3))
        actor2=rng.normal([-7.5,2-.3*i,.5],.08,(35,3))
        for collection,p in [(scans,static),(full,np.vstack([static,actor1,actor2]))]:
            collection.append(apply(np.linalg.inv(T@extrinsic),p)+rng.normal(0,.008,p.shape))
    np.savez(out/"sequence.npz",points=np.concatenate(scans),offsets=np.r_[0,np.cumsum([len(p) for p in scans])],timestamps=np.arange(len(scans))*.1)
    body=[p for _,p in load_sequence(out/"sequence.npz",cal)]
    # Static-only scans are a controlled oracle input for odometry.
    initial,edges,diagnostics=estimate(body)
    refined,graph=optimize(initial,edges)
    tracker=Tracker()
    for i,(T,p) in enumerate(zip(refined,full)):
        tracker.update(i,proposals(apply(T,cal.points(p)),background))
    def ate(poses):
        return float(np.sqrt(np.mean([np.sum((a[:3,3]-b[:3,3])**2) for a,b in zip(poses,truth)])))
    report={"seed":seed,"frames":len(scans),"initial_ate_m":ate(initial),"refined_ate_m":ate(refined),"loop_edges":sum(bool(d.get("loop")) for d in diagnostics),"tracks":len(tracker.tracks),"graph":graph,"registration":diagnostics,"limitations":["oracle static-only odometry","prebuilt background","synthetic matched calibration target"]}
    np.savez_compressed(out/"reconstruction.npz",poses=np.stack(refined),reference_poses=np.stack(truth),static_points=np.concatenate([apply(T,p) for T,p in zip(refined,body)]))
    (out/"tracks.json").write_text(json.dumps(tracker.tracks))
    (out/"report.json").write_text(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--out",default="outputs/phases234"); p.add_argument("--seed",type=int,default=8); a=p.parse_args()
    print(json.dumps(run(a.out,a.seed),indent=2))
