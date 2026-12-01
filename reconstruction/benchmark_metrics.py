"""Reference metrics, metric scale preserved; no implicit alignment."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from .calibration import Calibration

def trajectory(estimated,reference,times,lag=1):
    a,b,t=map(lambda x:np.asarray(x,float),(estimated,reference,times))
    if a.shape!=b.shape or a.ndim!=3 or a.shape[1:]!=(4,4) or t.shape!=(len(a),) or not np.isfinite(t).all() or np.any(np.diff(t)<=0) or not 1<=lag<len(a): raise ValueError("Invalid matched trajectory")
    for T in np.concatenate([a,b]): Calibration(T)
    delta=np.linalg.inv(b)@a
    rel=np.linalg.inv(np.linalg.inv(b[:-lag])@b[lag:])@(np.linalg.inv(a[:-lag])@a[lag:])
    rmse=lambda x:float(np.sqrt(np.mean(np.asarray(x)**2)))
    return dict(ate_rmse_m=rmse(np.linalg.norm(delta[:,:3,3],axis=1)),rotation_rmse_deg=rmse(Rotation.from_matrix(delta[:,:3,:3]).magnitude()*180/np.pi),rpe_translation_rmse_m=rmse(np.linalg.norm(rel[:,:3,3],axis=1)),rpe_rotation_rmse_deg=rmse(Rotation.from_matrix(rel[:,:3,:3]).magnitude()*180/np.pi),rpe_lag_frames=lag,rpe_mean_interval_s=float(np.mean(t[lag:]-t[:-lag])),frames=len(a),alignment="none; common metric frame required")

def geometry(points,reference,threshold=.1):
    p,q=np.asarray(points,float),np.asarray(reference,float)
    if any(x.ndim!=2 or x.shape[1:]!=(3,) or not len(x) or not np.isfinite(x).all() for x in (p,q)) or not np.isfinite(threshold) or threshold<=0: raise ValueError("Invalid point reference")
    a=cKDTree(q).query(p)[0];b=cKDTree(p).query(q)[0]
    precision=float(np.mean(a<=threshold));recall=float(np.mean(b<=threshold))
    return dict(precision=precision,completeness=recall,fscore=2*precision*recall/(precision+recall) if precision+recall else 0.,chamfer_mean_m=float((a.mean()+b.mean())/2),threshold_m=threshold)

def semantic_iou(predicted,reference,classes,ignore=-1):
    p,r=np.asarray(predicted),np.asarray(reference)
    if p.shape!=r.shape or not np.issubdtype(p.dtype,np.integer) or not np.issubdtype(r.dtype,np.integer) or classes<1: raise ValueError("Invalid semantic labels")
    keep=r!=ignore;p,r=p[keep],r[keep]
    if not len(r) or np.any((r<0)|(r>=classes)) or np.any((p<0)|(p>=classes)): raise ValueError("Invalid evaluated labels")
    scores={}
    for k in range(classes):
        union=np.count_nonzero((p==k)|(r==k))
        if union: scores[str(k)]=float(np.count_nonzero((p==k)&(r==k))/union)
    return dict(iou=scores,miou=float(np.mean(list(scores.values()))),samples=len(r))

def depth_metrics(predicted,reference):
    p,r=np.asarray(predicted,float),np.asarray(reference,float)
    if p.shape!=r.shape or not np.isfinite(p).all() or not np.isfinite(r).all() or np.any(p<0) or np.any(r<0): raise ValueError("Invalid depth arrays")
    mask=r>0
    if not mask.any(): raise ValueError("No reference depth")
    err=p[mask]-r[mask]
    return dict(mae_m=float(np.mean(abs(err))),rmse_m=float(np.sqrt(np.mean(err**2))),coverage=float(np.mean(p[mask]>0)),reference_pixels=int(mask.sum()))
