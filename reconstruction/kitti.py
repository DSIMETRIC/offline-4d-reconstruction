"""KITTI odometry adapter; user supplies authorized local dataset files."""
from pathlib import Path
import numpy as np

def read_calibration(path):
    data={}
    for line in Path(path).read_text().splitlines():
        if ":" in line:
            k,v=line.split(":",1); data[k]=np.fromstring(v,sep=" ")
    T=np.eye(4); T[:3]=data["Tr"].reshape(3,4)
    if not np.isfinite(T).all() or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-4) or np.linalg.det(T[:3,:3])<0: raise ValueError("Invalid Tr")
    return T

def read_scan(path):
    raw=np.fromfile(path,dtype="<f4")
    if len(raw)==0 or len(raw)%4 or not np.isfinite(raw).all(): raise ValueError("Invalid Velodyne file")
    return raw.reshape(-1,4)[:,:3].astype(float)

def load(root,sequence="00",limit=30):
    if limit<2: raise ValueError("At least two frames required")
    folder=Path(root)/"sequences"/sequence
    paths=sorted((folder/"velodyne").glob("*.bin"))[:limit]
    if len(paths)<2: raise ValueError("Missing Velodyne sequence")
    ids=[int(p.stem) for p in paths]
    if ids!=list(range(len(ids))): raise ValueError("Expected contiguous frames starting at zero")
    times=np.atleast_1d(np.loadtxt(folder/"times.txt"))[:len(paths)]
    if len(times)!=len(paths) or not np.isfinite(times).all() or np.any(np.diff(times)<=0): raise ValueError("Invalid timestamps")
    T=read_calibration(folder/"calib.txt")
    truth=None; reference=Path(root)/"poses"/(sequence+".txt")
    if reference.exists():
        rows=np.atleast_2d(np.loadtxt(reference))[:len(paths)]
        if rows.shape!=(len(paths),12) or not np.isfinite(rows).all(): raise ValueError("Invalid reference poses")
        camera=np.repeat(np.eye(4)[None],len(rows),axis=0); camera[:,:3,:]=rows.reshape(-1,3,4)
        lidar=camera@T
        truth=np.linalg.inv(lidar[0])@lidar
    return [read_scan(p) for p in paths],times,truth
