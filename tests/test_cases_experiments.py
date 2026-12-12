import importlib.util
from pathlib import Path

import numpy as np
import pytest

from learning_steady_states import cases

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cases_follow_the_paper():
    assert set(cases.CASES) == {"ring", "crystal", "soccer_ball", "predator_prey_static", "predator_prey_flock",
                                "fish_flocking", "anticipation", "ring_milling", "double_milling"}
    for c in cases.CASES.values():
        assert c.N == 40 and c.sim["tol"] == (1e-6 if "milling" in c.name else 1e-9)
    assert cases.get("crystal").space == dict(kind="bspline", P_tol=0.01, degree=3)
    system, x0, _ = cases.get("predator_prey_static").system(20)
    assert np.bincount(system.types).tolist() == [14, 6]
    with pytest.raises(KeyError):
        cases.get("unknown")


def test_case_pipeline_ring():
    case = cases.get("ring")
    snap = case.snapshots(case.generate(M=3, rng=0, N=12))
    fit = case.learn(snap)
    assert fit.by_type[0].regime == "zero-rhs"


@pytest.mark.filterwarnings("ignore")
def test_appendix_scripts_small(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    b = _load("appendix_b")
    b.main(["--case", "ring", "--study", "noise", "--M", "3", "--points", "3", "--out", str(tmp_path)])
    assert (tmp_path / "ring" / "theta-ring.png").exists()
    c = _load("appendix_c")
    c.main(["--study", "table", "--cases", "ring", "--pool", "4", "--M", "3", "--trials", "2",
            "--out", str(tmp_path / "c")])
    assert "Ring" in (tmp_path / "c" / "rows_table.tex").read_text()
