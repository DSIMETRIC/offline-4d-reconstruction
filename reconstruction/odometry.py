"""Incremental scan registration and verified loop candidates."""
import numpy as np
from .geometry import register
from .graph import Edge

def estimate(scans, loop_radius=1.0, min_separation=5):
    poses=[np.eye(4)]; edges=[]; diagnostics=[]
    sigma=np.array([.05]*3+[.025]*3)
    last=np.eye(4)
    for i in range(1,len(scans)):
        last,quality=register(scans[i],scans[i-1],last)
        poses.append(poses[-1]@last)
        edges.append(Edge(i-1,i,last.copy(),sigma))
        diagnostics.append({"i":i-1,"j":i,**quality})
    for j in range(min_separation,len(scans)):
        candidates=[i for i in range(j-min_separation+1) if np.linalg.norm(poses[i][:3,3]-poses[j][:3,3])<loop_radius]
        if not candidates: continue
        i=min(candidates,key=lambda k:np.linalg.norm(poses[k][:3,3]-poses[j][:3,3]))
        try: T,q=register(scans[j],scans[i],np.linalg.inv(poses[i])@poses[j])
        except ValueError: continue
        if q["overlap"]>.6 and q["rmse_m"]<.15:
            edges.append(Edge(i,j,T,sigma)); diagnostics.append({"i":i,"j":j,"loop":True,**q})
    return poses,edges,diagnostics
