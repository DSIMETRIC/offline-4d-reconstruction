"""Evaluate authorized local inputs or an explicitly synthetic metric fixture."""
import argparse,json,platform,time
from pathlib import Path
import numpy as np
from reconstruction.benchmark_metrics import trajectory,geometry,semantic_iou,depth_metrics
from reconstruction.benchmark_adapters import tum_trajectory,associate
from reconstruction.provenance import sha256,write_json

def run(input_path,out,dataset,rights):
    if not rights.strip() or not dataset.strip(): raise ValueError("Dataset and rights assertion required")
    start=time.perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    metrics={}
    with np.load(input_path,allow_pickle=False) as d:
        groups={"trajectory":("poses","reference_poses","timestamps"),"geometry":("points","reference_points"),"semantics":("labels","reference_labels","classes"),"depth":("depth","reference_depth")}
        functions={"trajectory":trajectory,"geometry":geometry,"semantics":semantic_iou,"depth":depth_metrics}
        for name,keys in groups.items():
            present=[k in d for k in keys]
            if any(present) and not all(present): raise ValueError("Incomplete metric group: "+name)
            if all(present):
                args=[d[k] for k in keys]
                if name=="semantics": args[-1]=int(args[-1])
                metrics[name]=functions[name](*args)
    if not metrics: raise ValueError("No evaluable metric groups")
    report=dict(dataset=dataset,rights_assertion=rights,input_sha256=sha256(input_path),metrics=metrics,evaluation_wall_s=time.perf_counter()-start,environment=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform()),scope="local reference metrics; not official leaderboard",reference_independence="caller responsibility")
    write_json(out/"report.json",report)
    lines=["# Benchmark report","",f"Dataset: {dataset}","",f"Input SHA-256: {report['input_sha256']}","",report["scope"],""]
    for group,values in metrics.items():
        lines.extend(["## "+group,"","| Metric | Value |","|---|---|"]+[f"| {k} | {json.dumps(v)} |" for k,v in values.items()]+[""])
    (out/"report.md").write_text("\n".join(lines))
    return report

def synthetic(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ref=np.repeat(np.eye(4)[None],5,axis=0);ref[:,0,3]=np.arange(5)
    est=ref.copy();est[:,0,3]+=.02*np.arange(5)
    points=np.array([[0,0,1],[1,0,1],[0,1,1.]])
    path=out/"synthetic_input.npz"
    np.savez(path,poses=est,reference_poses=ref,timestamps=np.arange(5)*.1,points=points+.01,reference_points=points,labels=[0,1,1],reference_labels=[0,1,0],classes=2,depth=[1.,2.,0.],reference_depth=[1.,2.,3.])
    return run(path,out,"synthetic analytic fixture","generated within repository")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input");p.add_argument("--synthetic",action="store_true");p.add_argument("--dataset");p.add_argument("--rights");p.add_argument("--out",default="outputs/benchmark");a=p.parse_args()
    if a.synthetic and a.input: p.error("Choose synthetic or input")
    if not a.synthetic and not all((a.input,a.dataset,a.rights)): p.error("Require input, dataset and rights")
    print(json.dumps(synthetic(a.out) if a.synthetic else run(a.input,a.out,a.dataset,a.rights),indent=2))
