"""Run independent synthetic sequence shards."""
import argparse,json,subprocess
from pathlib import Path
from reconstruction.batch import execute
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="outputs/batch");p.add_argument("--seeds",type=int,nargs="+",default=[8,9]);p.add_argument("--workers",type=int,default=2);p.add_argument("--backend",choices=["local","ray"],default="local");p.add_argument("--ray-address");p.add_argument("--revision");a=p.parse_args()
    revision=a.revision
    if not revision:
        revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        if subprocess.check_output(["git","status","--porcelain"],text=True).strip(): p.error("Dirty checkout: commit changes or provide explicit --revision")
    report=execute(a.out,a.seeds,revision,a.workers,a.backend,ray_address=a.ray_address)
    Path(a.out).mkdir(parents=True,exist_ok=True)
    tmp=Path(a.out)/"batch.tmp";tmp.write_text(json.dumps(report,indent=2));tmp.replace(Path(a.out)/"batch.json")
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report["completed"]==len(a.seeds) else 2)
