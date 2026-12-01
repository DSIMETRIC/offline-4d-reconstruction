"""Local-only adapters; no downloads. TUM association is deterministic nearest unused."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def tum_trajectory(path):
    rows=np.loadtxt(path,ndmin=2)
    if rows.shape[1]!=8 or not len(rows) or not np.isfinite(rows).all() or np.any(np.diff(rows[:,0])<=0) or not np.allclose(np.linalg.norm(rows[:,4:],axis=1),1,atol=.01): raise ValueError("Invalid TUM trajectory")
    poses=np.repeat(np.eye(4)[None],len(rows),axis=0)
    poses[:,:3,3]=rows[:,1:4];poses[:,:3,:3]=Rotation.from_quat(rows[:,4:]).as_matrix()
    return rows[:,0],poses

def associate(reference_times,estimated_times,max_delta=.02):
    r,e=np.asarray(reference_times,float),np.asarray(estimated_times,float)
    if any(x.ndim!=1 or not len(x) or not np.isfinite(x).all() or np.any(np.diff(x)<=0) for x in (r,e)) or max_delta<=0: raise ValueError("Invalid timestamps")
    pairs=[];used=set()
    for i,t in enumerate(e):
        lo,hi=np.searchsorted(r,[t-max_delta,t+max_delta])
        candidates=[j for j in range(lo,hi) if j not in used]
        if candidates:
            j=min(candidates,key=lambda j:abs(r[j]-t));used.add(j);pairs.append((i,j))
    return np.asarray(pairs,int).reshape(-1,2)

def semantickitti_labels(path,expected_points):
    raw=np.fromfile(Path(path),dtype="<u4")
    if len(raw)!=expected_points: raise ValueError("Point/label count mismatch")
    return (raw&65535).astype(int),(raw>>16).astype(int)
