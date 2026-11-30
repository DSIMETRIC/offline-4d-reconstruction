import numpy as np
import pytest
from reconstruction.uncertainty import backproject,empirical_coverage
from reconstruction.semantic import SemanticMap
from reconstruction.quality import compare,evaluate
from run_semantic import run,synthetic_fixture

def test_backprojection():
    K=np.diag([100.,100.,1.]);T=np.eye(4)
    p,c=backproject([0],[0],[2],K,T,.5,.03)
    np.testing.assert_allclose(p,[[0,0,2]])
    np.testing.assert_allclose(np.diag(c[0]),[.0001,.0001,.0009])
    _,b=backproject([0],[0],[2],K,T,.5,.03,np.eye(6)*.001)
    assert np.trace(b[0])>np.trace(c[0])

def test_view_votes():
    m=SemanticMap(2);p=np.array([[.02,.02,.02],[.03,.03,.03]]);c=np.repeat(np.eye(3)[None]*.001,2,axis=0)
    m.integrate(p,np.array([0,0]),c);m.integrate(p[:1],np.array([1]),c[:1])
    d=m.export();assert d["views"][0]==2 and d["agreement"][0]==.5

def test_quality_fail_closed():
    assert evaluate(None,1.)["status"]=="QUARANTINE"
    p=np.array([[0.,0.,0.],[1,0,0]]);l=np.array([0,1])
    assert evaluate(compare(p,l,p,l,2),1.)["status"]=="PASS"

def test_coverage():
    rng=np.random.default_rng(2);e=rng.normal(size=(5000,3));c=np.repeat(np.eye(3)[None],len(e),axis=0)
    assert .93<empirical_coverage(e,c)["empirical"]<.97

def test_semantic_pipeline(tmp_path):
    source=tmp_path/"fixture.npz";synthetic_fixture(source)
    result=run(source,tmp_path/"output","Synthetic")
    assert result["accepted_voxels"]>0
    assert (tmp_path/"output"/"manifest.json").exists()
    assert result["metrics"] is not None
