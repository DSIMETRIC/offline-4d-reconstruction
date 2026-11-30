"""Phase 6: semantic surface dataset export with fail-closed quality gates."""
import argparse
from pathlib import Path
import numpy as np
from reconstruction.semantic import SemanticFrame,SemanticMap,project
from reconstruction.quality import compare,evaluate
from reconstruction.provenance import manifest,write_json

def run(input_path,out,rights,classes=3,voxel=.1,min_views=2,min_agreement=.8,max_sigma=.15):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if min_views<1 or not 0<=min_agreement<=1 or not np.isfinite(max_sigma) or max_sigma<=0: raise ValueError("Invalid acceptance thresholds")
    m=SemanticMap(classes,voxel)
    with np.load(input_path,allow_pickle=False) as d:
        depth,labels,K,T=d["depth"],d["labels"],d["intrinsics"],d["world_camera"]
        if depth.ndim!=3 or not len(depth) or labels.shape!=depth.shape or K.shape!=(len(depth),3,3) or T.shape!=(len(depth),4,4): raise ValueError("Invalid view sequence")
        pose_cov=d["pose_cov"] if "pose_cov" in d else None
        if pose_cov is not None and pose_cov.shape!=(len(depth),6,6): raise ValueError("Invalid pose covariance sequence")
        for i in range(len(depth)):
            frame=SemanticFrame(depth[i],labels[i],K[i],T[i],None if pose_cov is None else pose_cov[i])
            m.integrate(*project(frame,classes))
        data=m.export()
        accepted=(data["views"]>=min_views)&(data["agreement"]>=min_agreement)&(data["sigma_proxy_m"]<=max_sigma)
        fraction=float(accepted.mean()) if len(accepted) else 0.
        metrics=None
        if "reference_points" in d and "reference_labels" in d and accepted.any():
            metrics=compare(data["points"][accepted],data["labels"][accepted],d["reference_points"],d["reference_labels"],classes)
    report=evaluate(metrics,fraction)
    report.update({"metrics":metrics,"voxels":len(accepted),"accepted_voxels":int(accepted.sum()),"pose_uncertainty_supplied":pose_cov is not None})
    if pose_cov is None:
        report["status"]="QUARANTINE"
        report["checks"]["pose_uncertainty_supplied"]={"pass":False}
    artifact=out/"semantic_map.npz";report_path=out/"quality.json"
    np.savez_compressed(artifact,**data,accepted=accepted)
    write_json(report_path,report)
    write_json(out/"manifest.json",manifest(input_path,[artifact,report_path],{"frame":"world","units":"m","classes":classes,"voxel_m":voxel,"min_views":min_views,"min_agreement":min_agreement,"max_sigma_proxy_m":max_sigma,"pixel_sigma_px":.5,"depth_sigma_m":.03,"algorithm":"semantic_surface_v1","status":report["status"],"covariance_convention":"left world perturbation, translation then rotation"},rights))
    return report

def synthetic_fixture(path, noisy=False):
    # Analytic plane at z=2m; two independent simulated views with same pose.
    h=w=40;K=np.array([[40.,0,19.5],[0,40.,19.5],[0,0,1.]])
    v,u=np.mgrid[:h,:w];labels=(u>=20).astype(int)
    # Independent reference grid samples the analytic surface, not fused output.
    y,x=np.meshgrid(np.linspace(-.95,.95,20),np.linspace(-.95,.95,20),indexing="ij")
    ref=np.column_stack([x.ravel(),y.ravel(),np.full(x.size,2. if noisy else 2.02)])
    rng=np.random.default_rng(42)
    depth=2+rng.normal(0,.002,(2,h,w)) if noisy else np.full((2,h,w),2.02)
    np.savez(path,depth=depth,labels=np.stack([labels,labels]),intrinsics=np.stack([K,K]),world_camera=np.stack([np.eye(4)]*2),pose_cov=np.stack([np.eye(6)*1e-6]*2),reference_points=ref,reference_labels=(ref[:,0]>=0).astype(int))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input");p.add_argument("--synthetic",action="store_true");p.add_argument("--noisy-fixture",action="store_true");p.add_argument("--out",default="outputs/semantic");p.add_argument("--rights");a=p.parse_args()
    if a.synthetic:
        Path(a.out).mkdir(parents=True,exist_ok=True);a.input=str(Path(a.out)/"fixture.npz");synthetic_fixture(a.input,noisy=a.noisy_fixture);a.rights="Generated synthetic fixture"
    elif not a.input or not a.rights: p.error("Supply --input and --rights, or --synthetic")
    result=run(a.input,a.out,a.rights)
    print(result)
    raise SystemExit(0 if result["status"]=="PASS" else 2)
