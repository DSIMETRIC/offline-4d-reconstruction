"""Deterministic synthetic offline mapping baseline; no real sensor claims."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def transform(p, r, t):
    return p @ r.T + t


def rigid_fit(a, b):
    ac, bc = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a-ac).T @ (b-bc))
    d = np.eye(3)
    d[-1,-1] = np.linalg.det(vt.T @ u.T)
    r = vt.T @ d @ u.T
    return r, bc-r@ac


def icp(scan, reference, initial_t, iterations=40, gate=.6):
    r, t = np.eye(3), np.array(initial_t, dtype=float)
    tree = cKDTree(reference)
    for _ in range(iterations):
        p = transform(scan,r,t)
        distances, idx = tree.query(p)
        keep = distances < gate
        if keep.sum() < 6:
            raise ValueError('Insufficient registration correspondences')
        dr, dt = rigid_fit(p[keep], reference[idx[keep]])
        r, t = dr@r, dr@t+dt
        if np.linalg.norm(dt)+np.linalg.norm(dr-np.eye(3)) < 1e-7:
            break
    return r,t


def voxelize(p, size=.1):
    _, inv = np.unique(np.floor(p/size).astype(int), axis=0, return_inverse=True)
    sums = np.zeros((inv.max()+1,3))
    np.add.at(sums, inv, p)
    return sums / np.bincount(inv)[:,None]


def run(out, seed=7, frames=12):
    if frames < 2: raise ValueError('Need at least two frames')
    rng=np.random.default_rng(seed)
    world=rng.uniform([-8,-5,-1],[8,5,3],(2500,3))
    actor=rng.uniform(-.3,.3,(100,3))
    scans=[]; truth=[]; estimates=[]; tracks=[]; actor_truth=[]
    reference=None
    for i in range(frames):
        t=np.array([.25*i,.1*np.sin(i),0.])
        yaw=.012*i
        r=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
        center=np.array([2.,-2+.25*i,.5])
        points=np.vstack([world,actor+center])
        labels=np.r_[np.zeros(len(world),int),np.ones(len(actor),int)]
        local=(points-t)@r+rng.normal(0,.01,points.shape)
        # Oracle semantic labels: deliberately isolates geometry from segmentation.
        static=local[labels==0]
        if reference is None:
            reference=static.copy(); er,et=np.eye(3),np.zeros(3)
        else:
            er,et=icp(static,reference,t+rng.normal(0,.06,3))
        scans.append(transform(static,er,et))
        estimates.append(et); truth.append(t)
        tracks.append(transform(local[labels==1],er,et).mean(0)); actor_truth.append((actor+center).mean(0))
    cloud=voxelize(np.vstack(scans))
    truth,estimates,tracks,actor_truth=map(np.asarray,(truth,estimates,tracks,actor_truth))
    a=cKDTree(world).query(cloud)[0]; b=cKDTree(cloud).query(world)[0]
    metrics={'ate_translation_rmse_m':float(np.sqrt(np.mean(np.sum((truth-estimates)**2,axis=1)))), 'rpe_translation_rmse_m':float(np.sqrt(np.mean(np.sum((np.diff(truth,axis=0)-np.diff(estimates,axis=0))**2,axis=1)))), 'chamfer_mean_symmetric_m':float((a.mean()+b.mean())/2), 'completeness_at_0_1m':float(np.mean(b<.1)), 'actor_centroid_rmse_m':float(np.sqrt(np.mean(np.sum((tracks-actor_truth)**2,axis=1)))), 'frames':frames,'seed':seed,'oracle_dynamic_labels':True}
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'scene.npz',static_points=cloud,ego_estimates=estimates,ego_truth=truth,actor_centroids=tracks,actor_truth=actor_truth,time_s=np.arange(frames)*.1)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    with (out/'static.ply').open('w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(cloud)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n'); np.savetxt(f,cloud,fmt='%.5f')
    return metrics


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='outputs'); p.add_argument('--seed',type=int,default=7); p.add_argument('--frames',type=int,default=12); args=p.parse_args(); print(json.dumps(run(args.out,args.seed,args.frames),indent=2))
