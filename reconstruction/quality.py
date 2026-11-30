"""Independent reference metrics and explicit research quality gates."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree

def compare(points,labels,reference_points,reference_labels,classes,distance=.1):
    p,q=np.asarray(points,float),np.asarray(reference_points,float)
    a,b=np.asarray(labels),np.asarray(reference_labels)
    if p.ndim!=2 or q.ndim!=2 or p.shape[1:]!=(3,) or q.shape[1:]!=(3,) or a.shape!=(len(p),) or b.shape!=(len(q),) or not len(p) or not len(q) or not np.isfinite(p).all() or not np.isfinite(q).all() or not np.issubdtype(a.dtype,np.integer) or not np.issubdtype(b.dtype,np.integer) or np.any(a<0) or np.any(a>=classes) or np.any(b<0) or np.any(b>=classes) or distance<=0: raise ValueError("Invalid independent reference")
    da,ia=cKDTree(q).query(p);db,ib=cKDTree(p).query(q)
    precision=float(np.mean(da<=distance));coverage=float(np.mean(db<=distance))
    # Reference-space semantic IoU counts unmatched references as false negatives.
    # Also count predicted voxels outside reference tolerance as false positives.
    matched=db<=distance
    ious={}
    for k in range(classes):
        truth=b==k;pred=matched&(a[ib]==k)
        tp=np.count_nonzero(truth&pred);union=np.count_nonzero(truth|pred)+np.count_nonzero((a==k)&(da>distance))
        if union: ious[str(k)]=float(tp/union)
    return {"precision":precision,"completeness":coverage,"chamfer_mean_m":float((da.mean()+db.mean())/2),"reference_semantic_accuracy":float(np.mean(matched&(a[ib]==b))),"reference_sample_iou":ious,"mean_reference_sample_iou":float(np.mean(list(ious.values()))) if ious else None,"distance_threshold_m":distance}

@dataclass(frozen=True)
class Gates:
    min_precision: float=.9
    min_completeness: float=.8
    min_semantic_iou: float=.75
    min_accepted_fraction: float=.5
    def __post_init__(self):
        if any(not 0<=v<=1 for v in vars(self).values()): raise ValueError("Invalid quality thresholds")

def evaluate(metrics,accepted_fraction,gates=Gates()):
    checks={}
    for key,threshold in [("precision",gates.min_precision),("completeness",gates.min_completeness),("mean_reference_sample_iou",gates.min_semantic_iou)]:
        value=None if metrics is None else metrics.get(key)
        checks[key]={"value":value,"minimum":threshold,"pass":bool(value is not None and np.isfinite(value) and value>=threshold)}
    checks["accepted_fraction"]={"value":accepted_fraction,"minimum":gates.min_accepted_fraction,"pass":bool(np.isfinite(accepted_fraction) and accepted_fraction>=gates.min_accepted_fraction)}
    return {"status":"PASS" if all(c["pass"] for c in checks.values()) else "QUARANTINE","checks":checks,"scope":"research thresholds; not safety certification"}
