import numpy as np
from scripts.phase2f_finalise_model import ci, crossfit, metrics

def test_ci_reports_five_repeat_interval():
    result=ci([.001,.002,.0015,.0008,.0012])
    assert result["n_repeats"]==5
    assert result["lower"] < result["mean"] < result["upper"]

def test_crossfit_calibration_is_complete():
    rng=np.random.default_rng(42)
    y=np.tile([0,1],500)
    p=np.clip(.04+.5*y+rng.normal(0,.08,len(y)),.001,.999)
    out=crossfit(y,p)
    assert set(out)=={"sigmoid","isotonic"}
    assert all(np.isfinite(v).all() and ((v>=0)&(v<=1)).all() for v in out.values())

def test_metrics_are_finite():
    y=np.array([0,1,0,1])
    p=np.array([.1,.8,.2,.7])
    assert all(np.isfinite(v) for v in metrics(y,p).values())
