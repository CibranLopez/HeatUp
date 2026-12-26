"""Competing phases from the public OPTIMADE endpoint (no network: the pages are canned)."""
import urllib.parse

import pytest

from heatup.core.config import cfg
from heatup.prepare import phases as ph


def _entry(i, els, e, frac=1):
    n = len(els)
    return {"id": f"mp-{i}", "attributes": {
        "_mp_stability": {"gga_gga+u": {"energy_above_hull": e}} if e is not None else {},
        "lattice_vectors": [[4, 0, 0], [0, 4, 0], [0, 0, 4]], "cartesian_site_positions": [[2.0 * k] * 3 for k in range(n)],
        "species": [{"name": x, "chemical_symbols": [x] if frac == 1 else [x, "vacancy"]} for x in els], "species_at_sites": list(els)}}


DATA = [_entry(1, ["Li"], 0.0), _entry(2, ["Li", "S"], 0.0), _entry(3, ["Li", "S"], 0.05), _entry(4, ["Li", "S"], 0.4),
        _entry(5, ["S"], None), _entry(6, ["S"], 0.0, frac=0.5), _entry(7, ["S"], 0.01)]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("MP_API_KEY", raising=False)
    yield
    cfg.reset()


def _pages(url, size=3):
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    assert q["filter"] == ['elements HAS ONLY "Li","S"']
    o = int(q["page_offset"][0])
    return {"data": DATA[o:o + size], "meta": {"data_returned": len(DATA)}}


def test_all_pages_window_and_cap(monkeypatch, tmp_path):
    monkeypatch.setattr(ph, "_optimade_get", _pages)
    assert [d.material_id for d in ph._mp_query(frozenset({"Li", "S"}))] == ["mp-1", "mp-7", "mp-2", "mp-3"]
    cfg.phases.mp_max_per_chemsys = 1
    assert [d.material_id for d in ph._mp_query(frozenset({"Li", "S"}))] == ["mp-1", "mp-7", "mp-2"]
    out = ph.fetch_mp_phases(frozenset({"Li", "S"}), str(tmp_path))
    assert [p.mp_id for p in out] == ["mp-1", "mp-7", "mp-2"] and {p.formula for p in out} == {"Li", "S", "LiS"}


def test_a_broken_query_is_no_partial_hull(monkeypatch):
    def broken(url):
        if "page_offset=0" in url:
            return _pages(url)
        raise OSError("connection lost")
    monkeypatch.setattr(ph, "_optimade_get", broken)
    with pytest.raises(ph.MPQueryFailed):
        ph._mp_query(frozenset({"Li", "S"}))
    cfg.phases.mp_optimade = False
    monkeypatch.setattr(ph, "_optimade_get", lambda u: pytest.fail("not allowed"))
    assert ph._mp_query(frozenset({"Li", "S"})) == []


def test_no_verdict_on_an_unanswered_query(monkeypatch, tmp_path):
    """26 Dec 2026: the host was closed, 16 materials were accepted on hulls without the Materials Project phases."""
    from ase.build import bulk

    import heatup
    from heatup.analyze.hull import zero_k_hull
    els = frozenset({"Cu", "Au"})
    cfg.calc.backend, cfg.calc.device, cfg.run.in_process = "emt", "cpu", ["relax"]
    cfg.phases.candidates_root, cfg.phases.database_root = str(tmp_path / "c"), str(tmp_path / "d")
    cfg.phases.sources = ["database", "mp-api"]
    for f, a in (("Cu", bulk("Cu", "fcc", a=3.7)), ("Au", bulk("Au", "fcc", a=4.1)), ("CuAu", bulk("CuAu", "cesiumchloride", a=3.1))):
        d = ph.write_phase(str(tmp_path / "d"), f, "x", a)
        assert heatup.run_step("relax", d)

    def closed(url):
        raise OSError("403 Forbidden")
    monkeypatch.setattr(ph, "_optimade_get", closed)
    assert ph.fetch_mp_phases(els, cfg.phases.candidates_root) == []
    assert "403" in ph.unanswered_query(els) and "403" in zero_k_hull(d)["undecided"][0]
    opt = heatup.ScreenOptions(compute=False, gates=["thermodynamic"])
    r = heatup.screen(d, "pre_md", options=opt, pre_md_hull_reject_eV=1.0)
    assert r.verdict == "inconclusive" and "NOT decisive" in " ".join(r.reasons)
    assert heatup.screen(d, "pre_md", options=opt, pre_md_hull_reject_eV=-1.0).verdict == "reject"      # more phases can only raise the distance
    monkeypatch.setattr(ph, "_optimade_get", lambda u: {"data": [], "meta": {"data_returned": 0}})
    ph.fetch_mp_phases(els, cfg.phases.candidates_root)                                                 # answered: there are none
    assert ph.unanswered_query(els) is None and heatup.screen(d, "pre_md", options=opt, pre_md_hull_reject_eV=1.0).verdict == "accept"


def test_steps_in_this_process(monkeypatch, tmp_path):
    """``run.in_process``: no child process; everything else as usual."""
    import subprocess

    from ase.build import bulk

    import heatup
    from heatup.compute import runtime
    d = ph.write_phase(str(tmp_path), "Cu", "Fm-3m", bulk("Cu", "fcc", a=3.7))
    cfg.calc.backend, cfg.calc.device = "emt", "cpu"
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1))
    assert not heatup.run_step("relax", d)
    cfg.run.in_process = ["relax"]
    assert heatup.run_step("relax", d) and d.has_relaxation()


def test_screen_can_be_called_whatever_was_imported_first():
    import subprocess
    import sys
    for first in ("heatup.ScreenOptions", "heatup.screen", "heatup.cfg"):
        code = f"import heatup; {first}; r = heatup.screen('nowhere/X/a'); assert r.verdict == 'inconclusive'; from heatup.screen import screen; screen('nowhere/X/a')"
        assert subprocess.run([sys.executable, "-c", code]).returncode == 0, first


def test_a_0K_hull_runs_no_pending_md(monkeypatch, tmp_path):
    """The MD that another target's plan left pending on a competitor is not run by a pre-MD screening."""
    from ase.build import bulk

    import heatup
    from heatup.compute import execute
    from heatup.core import ledger
    asked = []
    monkeypatch.setattr(execute, "run_plan", lambda targets, steps=None, **k: asked.append(steps) or [])
    d = ph.write_phase(str(tmp_path), "Cu", "Fm-3m", bulk("Cu", "fcc", a=3.6))
    heatup.screen(d.path, stage="pre_md", options=heatup.ScreenOptions(gates=["thermodynamic"], operating_T=600.0,
                  config={"terms.vibrational": "H-TS", "phases.sources": ["database"], "phases.database_root": str(tmp_path)}))
    assert asked == [["relax"]] and "md" in ledger.COMPUTE_STEPS
