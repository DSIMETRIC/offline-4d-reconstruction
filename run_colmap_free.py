"""Prepare or train a static metric Gaussian scene from calibrated synchronized inputs."""
import argparse,json
from pathlib import Path
import numpy as np
from reconstruction.colmap_free import camera_poses,lidar_depth,initialize
from reconstruction.provenance import sha256

def run(input_path,fusion_path,out,steps=0,voxel=.1):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with np.load(fusion_path,allow_pickle=False) as f: body=f["poses"]
    with np.load(input_path,allow_pickle=False) as d:
        rgb,K=d["rgb"],d["intrinsics"]
        poses=camera_poses(body,d["body_camera"],d["body_indices"],d["camera_indices"])
        points=d["train_lidar_world"];eval_points=d["evaluation_lidar_world"]
        train,test=d["train_indices"],d["test_indices"]
    if rgb.ndim!=4 or rgb.shape[-1]!=3 or not np.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>1 or K.shape!=(len(rgb),3,3) or len(poses)!=len(rgb) or not np.isfinite(K).all() or np.any(K[:,0,0]<=0) or np.any(K[:,1,1]<=0): raise ValueError("Invalid calibrated views")
    if any(x.ndim!=1 or not np.issubdtype(x.dtype,np.integer) or not len(x) or np.any(x<0) or np.any(x>=len(rgb)) for x in (train,test)) or len(set(train))!=len(train) or len(set(test))!=len(test) or set(train)&set(test): raise ValueError("Invalid train/test split")
    h,w=rgb.shape[1:3]
    depth=np.zeros((len(rgb),h,w))
    for j in train: depth[j]=lidar_depth(points,K[j],poses[j],h,w)
    for j in test: depth[j]=lidar_depth(eval_points,K[j],poses[j],h,w)
    p,c,s=initialize(points,rgb[train],K[train],poses[train],voxel)
    np.savez_compressed(out/"initial_gaussians.npz",means=p,colors=c,scales=s)
    report={"status":"PREPARED","gaussians":len(p),"train_views":len(train),"held_out_views":len(test),"training_depth_pixels":int(np.count_nonzero(depth[train])),"evaluation_depth_pixels":int(np.count_nonzero(depth[test])),"input_sha256":sha256(input_path),"fusion_sha256":sha256(fusion_path),"limitations":["static scene","fixed camera poses","supplied synchronized associations and static LiDAR split","reference independence must be established by caller"]}
    if steps:
        from reconstruction.metric_gaussians import train as optimize
        model,metrics=optimize(p,c,s,rgb,K,poses,depth,train,test,steps)
        np.savez_compressed(out/"gaussians.npz",**model)
        report.update(status="TRAINED",metrics=metrics)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--fusion",required=True);p.add_argument("--out",default="outputs/colmap_free");p.add_argument("--steps",type=int,default=0);p.add_argument("--voxel",type=float,default=.1);a=p.parse_args()
    print(json.dumps(run(a.input,a.fusion,a.out,a.steps,a.voxel),indent=2))
