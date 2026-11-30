"""Fuse calibrated depth and optionally optimize static Gaussians from RGB."""
import argparse
from pathlib import Path
import numpy as np
from reconstruction.tsdf import TSDF

def run(input_path,out,origin,shape,voxel=.05,neural=False,steps=100):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    volume=TSDF(origin,shape,voxel,3*voxel)
    with np.load(input_path,allow_pickle=False) as d:
        depth,K,T=d["depth"],d["intrinsics"],d["world_camera"]
        if depth.ndim!=3 or K.shape!=(len(depth),3,3) or T.shape!=(len(depth),4,4): raise ValueError("Mismatched calibrated views")
        for a,b,c in zip(depth,K,T): volume.integrate(a,b,c)
        points=volume.surface_points()
        np.savez_compressed(out/"tsdf.npz",points=points,values=volume.values,weights=volume.weights,origin=volume.origin,voxel=voxel)
        if neural:
            from reconstruction.neural import train_gaussians
            result=train_gaussians(points,d["rgb"],K,T,steps)
            np.savez_compressed(out/"gaussians.npz",**result)
    return len(points)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--out",default="outputs/dense");p.add_argument("--origin",type=float,nargs=3,required=True);p.add_argument("--shape",type=int,nargs=3,required=True);p.add_argument("--voxel",type=float,default=.05);p.add_argument("--neural",action="store_true");p.add_argument("--steps",type=int,default=100);a=p.parse_args()
    print("Surface samples:",run(a.input,a.out,a.origin,a.shape,a.voxel,a.neural,a.steps))
