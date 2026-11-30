"""Local and optional Ray batch execution with verified completed-shard recovery."""
import hashlib,json,os,time,tempfile,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from reconstruction.provenance import sha256
from run_offline import run

def fingerprint(seed,revision):
    return hashlib.sha256(json.dumps({"seed":seed,"revision":revision,"pipeline":"offline"},sort_keys=True).encode()).hexdigest()[:24]

def shard(root,seed,revision,retries=1):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    key=fingerprint(seed,revision);dest=root/key
    if dest.exists():
        try:
            done=json.loads((dest/"done.json").read_text())
            if done["key"]==key and all(sha256(dest/n)==h for n,h in done["hashes"].items()) and set(done["hashes"])=={"report.json","reconstruction.npz","tracks.json","sequence.npz"}:
                return {**done,"cached":True}
        except (OSError,ValueError,KeyError,TypeError): pass
        shutil.rmtree(dest)
    for attempt in range(retries+1):
        start=time.perf_counter();tmp=Path(tempfile.mkdtemp(prefix=key+"-",dir=root))
        try:
            report=run(tmp,seed)
            names=["report.json","reconstruction.npz","tracks.json","sequence.npz"]
            result={"key":key,"seed":seed,"revision":revision,"status":"COMPLETED","attempt":attempt+1,"seconds":time.perf_counter()-start,"frames":report["frames"],"ate_m":report["refined_ate_m"],"hashes":{n:sha256(tmp/n) for n in names}}
            (tmp/"done.json").write_text(json.dumps(result,allow_nan=False))
            os.replace(tmp,dest)
            return {**result,"cached":False}
        except Exception as exc:
            shutil.rmtree(tmp,ignore_errors=True)
            if attempt==retries: return {"key":key,"seed":seed,"status":"FAILED","error":str(exc),"attempt":attempt+1,"cached":False}

def execute(root,seeds,revision,workers=2,backend="local",retries=1,ray_address=None):
    if workers<1 or retries<0 or not revision or not seeds or len(set(seeds))!=len(seeds): raise ValueError("Invalid batch configuration")
    root=str(Path(root).resolve());start=time.perf_counter()
    if backend=="ray":
        import ray
        ray.init(address=ray_address,**({} if ray_address else {"num_cpus":workers}))
        try:
            remote=ray.remote(num_cpus=1,max_retries=0)(shard)
            results=ray.get([remote.remote(root,s,revision,retries) for s in seeds])
        finally: ray.shutdown()
    elif backend=="local":
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs=[pool.submit(shard,root,s,revision,retries) for s in seeds]
            results=[j.result() for j in jobs]
    else: raise ValueError("Unknown backend")
    elapsed=time.perf_counter()-start;fresh=[r for r in results if r["status"]=="COMPLETED" and not r["cached"]]
    return {"backend":backend,"wall_seconds":elapsed,"new_frames_per_second":sum(r["frames"] for r in fresh)/max(elapsed,1e-9),"completed":sum(r["status"]=="COMPLETED" for r in results),"cached":sum(r["cached"] for r in results),"jobs":results}
