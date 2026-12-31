import json
import subprocess
import sys

from pairs.config import ROOT


def _r():
    return json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))


def test_results_claims_consistent():
    r = _r()
    assert r["n_claims"] == len(r["claims"])
    assert r["n_pass"] == sum(v["pass"] for v in r["claims"].values())
    assert r["post_hoc"]["n_pass"] == sum(r["post_hoc"][k]["pass"] for k in ("c4", "c5", "c6", "c7"))


def test_counts_consistent():
    r = _r()
    s = r["screen"]
    assert s["total"]["none"] == sum(s["counts"]["none"]) == r["prose"]["n_selected"]
    assert len(s["counts"]["none"]) == r["data"]["n_windows"]
    assert s["total"]["none"] >= s["total"]["bh"] >= s["total"]["holm"] >= s["total"]["bonferroni"]
    assert sum(s["pvalue_hist"]) == r["prose"]["n_pair_windows"] == r["data"]["n_windows"] * r["data"]["n_pairs"]


def test_documents_in_sync():
    for script in ("render.py", "make_notebook.py"):
        out = subprocess.run([sys.executable, str(ROOT / "tools" / script), "--check"], capture_output=True, text=True)
        assert out.returncode == 0, out.stdout + out.stderr
