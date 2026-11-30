"""Content-addressed artifact manifests with explicit dataset rights assertions."""
import hashlib,json
from pathlib import Path

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def manifest(source,artifacts,metadata,rights):
    if not isinstance(rights,str) or not rights.strip(): raise ValueError("Declare source usage rights")
    return {"schema_version":"1.0","source":{"name":Path(source).name,"sha256":sha256(source),"rights_assertion":rights},"artifacts":[{"name":Path(p).name,"sha256":sha256(p),"bytes":Path(p).stat().st_size} for p in artifacts],"metadata":metadata}

def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")
