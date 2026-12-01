import numpy as np
import pytest
from reconstruction.benchmark_metrics import trajectory,geometry,semantic_iou,depth_metrics
from reconstruction.benchmark_adapters import associate,tum_trajectory,semantickitti_labels
from run_benchmark import synthetic

def test_trajectory():
    r=np.repeat(np.eye(4)[None],3,axis=0);r[:,0,3]=[0,1,2];e=r.copy();e[:,0,3]+=[0,.1,.2]
    m=trajectory(e,r,[0,1,2])
    assert m["ate_rmse_m"]==pytest.approx(np.sqrt(.05/3))
    assert m["rpe_translation_rmse_m"]==pytest.approx(.1)

def test_geometry():
    p=np.array([[0,0,0],[1,0,0.]])
    assert geometry(p,p)["fscore"]==1

def test_semantics_depth():
    assert semantic_iou(np.array([0,1]),np.array([0,0]),2)["miou"]==.25
    assert depth_metrics([1,0],[1,2])["coverage"]==.5

def test_adapters(tmp_path):
    p=tmp_path/"tum.txt";p.write_text("0 0 0 0 0 0 0 1\n1 1 0 0 0 0 0 1\n")
    t,T=tum_trajectory(p);assert T[1,0,3]==1
    assert associate(t,[.01,1.01]).tolist()==[[0,0],[1,1]]
    q=tmp_path/"labels";np.array([3+(7<<16)],dtype="<u4").tofile(q)
    a,b=semantickitti_labels(q,1);assert a[0]==3 and b[0]==7

def test_report(tmp_path):
    r=synthetic(tmp_path);assert "synthetic" in r["dataset"] and len(r["metrics"])==4
    assert (tmp_path/"report.md").exists()
