"""CPU scene composition from legacy tracks; optional calibrated GPU training."""
import argparse,json
from pathlib import Path
import numpy as np
from reconstruction.dynamic_gaussians import actors_from_tracks,compose,initialize_model
from reconstruction.provenance import sha256,write_json

def run(reconstruction,tracks,out,frame_period=.1,voxel=.1,views=None,steps=0):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if not np.isfinite(frame_period) or frame_period<=0 or steps<0: raise ValueError("Invalid configuration")
    with np.load(reconstruction,allow_pickle=False) as d:
        times=np.arange(len(d["poses"]))*frame_period
        static=initialize_model(d["static_points"],voxel)
    history=json.loads(Path(tracks).read_text())
    train=np.arange(len(times));test=np.array([],int)
    if views is not None:
        with np.load(views,allow_pickle=False) as d:
            rgb,K,poses,depth,frames,train,test=[d[k] for k in ("rgb","intrinsics","world_camera","depth","frame_indices","train_indices","test_indices")]
        n=len(rgb)
        if rgb.ndim!=4 or rgb.shape[-1]!=3 or not np.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>1 or K.shape!=(n,3,3) or poses.shape!=(n,4,4) or depth.shape!=rgb.shape[:3] or not np.isfinite(depth).all() or np.any(depth<0) or frames.shape!=(n,) or not np.issubdtype(frames.dtype,np.integer) or np.any(frames<0) or np.any(frames>=len(times)): raise ValueError("Invalid views")
        for ids in (train,test):
            if ids.ndim!=1 or not len(ids) or not np.issubdtype(ids.dtype,np.integer) or np.any(ids<0) or np.any(ids>=n) or len(set(ids))!=len(ids): raise ValueError("Invalid split")
        if set(frames[train])&set(frames[test]): raise ValueError("Training/evaluation frames overlap")
        train_frames=frames[train]
    else: train_frames=train
    actors=actors_from_tracks(history,times,train_frames,voxel,2.01*frame_period)
    report=dict(status="PREPARED",actors=len(actors),frames=len(times),static_gaussians=len(static["means"]),input_sha256=sha256(reconstruction),tracks_sha256=sha256(tracks),limitations=["legacy tracks are centroid-only with identity rotations","static map may include evaluation observations","fixed trajectories condition evaluation","no nonrigid deformation","no ground truth claim"])
    if steps:
        if views is None: raise ValueError("Training requires calibrated views")
        from reconstruction.dynamic_render import train as optimize
        models,metrics=optimize(static,actors,rgb,K,poses,times[frames],depth,train,test,steps)
        static=models[-1];actors={k:(models[k],v[1]) for k,v in actors.items()}
        report.update(status="TRAINED",metrics=metrics,views_sha256=sha256(views))
    np.savez_compressed(out/"static.npz",**static)
    for k,(m,tr) in actors.items(): np.savez_compressed(out/f"actor_{k}.npz",**m,times=tr.times,poses=tr.poses,max_gap=tr.max_gap)
    snapshots=[]
    for i,t in enumerate(times):
        scene=compose(static,actors,t)
        np.savez_compressed(out/f"frame_{i:04d}.npz",**scene)
        snapshots.append(dict(frame=i,time_s=float(t),gaussians=len(scene["means"]),active_actors=len(set(scene["actor_ids"])-{-1})))
    report["snapshots"]=snapshots
    write_json(out/"report.json",report)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--reconstruction",required=True);p.add_argument("--tracks",required=True);p.add_argument("--out",default="outputs/dynamic_gaussians");p.add_argument("--frame-period",type=float,default=.1);p.add_argument("--voxel",type=float,default=.1);p.add_argument("--views");p.add_argument("--steps",type=int,default=0);a=p.parse_args()
    print(json.dumps(run(a.reconstruction,a.tracks,a.out,a.frame_period,a.voxel,a.views,a.steps),indent=2))
