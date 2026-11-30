import numpy as np
from reconstruct import rigid_fit, transform, run

def test_rigid_fit():
    a=np.random.default_rng(1).normal(size=(30,3)); r=np.array([[0,-1,0],[1,0,0],[0,0,1]]); t=np.array([1,2,3]); b=transform(a,r,t); rr,tt=rigid_fit(a,b); np.testing.assert_allclose(transform(a,rr,tt),b,atol=1e-10)

def test_pipeline(tmp_path):
    m=run(tmp_path); assert m['ate_translation_rmse_m']<.05; assert m['completeness_at_0_1m']>.95; assert m['actor_centroid_rmse_m']<.05; assert (tmp_path/'static.ply').exists()

def test_repeatability(tmp_path):
    assert run(tmp_path/'a',frames=4)==run(tmp_path/'b',frames=4)
