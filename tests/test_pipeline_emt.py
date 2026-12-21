"""End-to-end runs with the EMT test potential (Ag/Au/Cu).  Slow (minutes): ``pytest -m slow``.

One phase at a time through the public entry points: ``screen`` (plans and computes what the gates need, target and
competitors) and ``evaluate`` (reads the files and judges them).
"""
import os

import numpy as np
import pytest
from ase.build import bulk
from ase.io import write

from heatup import cfg, evaluate, run_step, screen
from heatup.core import ledger
from heatup.core.layout import PhaseDir

pytestmark = pytest.mark.slow


def put(root, mat, lab, atoms):
    d = os.path.join(root, mat, lab)
    os.makedirs(d, exist_ok=True)
    write(os.path.join(d, "POSCAR"), atoms, format="vasp", direct=True, sort=True)
    return d


def _apply(root):
    cfg.calc.backend, cfg.calc.device = "emt", "cpu"
    cfg.md.n_steps, cfg.md.min_cell_A = 6000, 8.0
    cfg.analysis.equil_ps, cfg.analysis.block_ps = 1.0, 1.0
    cfg.gates.min_production_ps = 2.0
    cfg.harmonic.supercell = (2, 2, 2)
    cfg.phases.sources = ["database"]
    cfg.phases.database_root = root
    cfg.phases.candidates_root = os.path.join(root, "_cand")
    cfg.hull.temperatures = list(range(0, 701, 100))
    cfg.hull.operating_T = 300.0


def run(d, **kw):
    """Compute what the gates need (``screen``), then the full report (``evaluate``)."""
    gates = kw.pop("gates", None)
    screen(d, "post_md", operating_T=300.0, md_temperatures=[300.0], device="cpu", gates=gates, **kw)
    return evaluate(d, operating_T=300.0, gates=gates, save_figure=False)


@pytest.fixture(scope="module")
def ag_au_cu(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("db"))
    put(root, "Ag", "Fm-3m", bulk("Ag", "fcc", a=4.09, cubic=True))
    put(root, "Au", "Fm-3m", bulk("Au", "fcc", a=4.08, cubic=True))
    put(root, "Cu", "Fm-3m", bulk("Cu", "fcc", a=3.61, cubic=True))
    cuau = bulk("Cu", "fcc", a=3.85, cubic=True)
    cuau.set_chemical_symbols(["Cu", "Au", "Au", "Cu"])
    put(root, "CuAu", "P4-mmm", cuau)
    c3a = bulk("Cu", "fcc", a=3.75, cubic=True)
    c3a[0].symbol = "Au"
    tgt = put(root, "Cu3Au", "Pm-3m", c3a)
    return root, tgt


@pytest.fixture(autouse=True)
def _emt_config(ag_au_cu):          # conftest resets cfg before every test; re-apply the EMT setup
    _apply(ag_au_cu[0])


def test_cu3au_passes_all_gates_and_is_on_the_hull(ag_au_cu):
    root, tgt = ag_au_cu
    r = run(tgt)
    assert r["overall"] == "ok", r["flags"]
    assert r["vibrational"]["status"] == "ok", r["vibrational"]["message"]
    assert r["mechanical"]["born_stable"] and r["mechanical"]["bulk_GPa"] > 100
    assert r["structural_transition"]["status"] == "ok", r["structural_transition"]
    th = r["thermodynamic"]
    assert th["status"] == "ok" and th["e_hull_at_T_eV"] < 1e-3          # EMT: ordered Cu3Au is below Cu-Au
    assert set(th["decomposition"] or {}) <= {"Cu/Fm-3m", "Au/Fm-3m", "CuAu/P4-mmm"}
    ph = PhaseDir(tgt)
    assert os.path.exists(os.path.join(ph.harmonic_dir, "harmonic.json"))
    from heatup.analyze.thermo import load_harmonic
    assert load_harmonic(tgt)["modes"].total_weight == pytest.approx(3.0)   # primitive-cell reduction guard
    assert os.path.exists(ph.join("stability", "report_post_md.json"))


def test_harmonic_and_md_free_energies_agree(ag_au_cu):
    """Cu3Au in EMT is a nearly harmonic crystal: H-TS (enthalpy and entropy from the 300 K MD, classical) and the harmonic
    free energy (quantum) agree at 300 K to a few meV/atom (quantum correction ~ (hw)^2 / 24kT per mode)."""
    from heatup.analyze.thermo import free_energy
    _, tgt = ag_au_cu
    T = np.array([300.0])
    ha = free_energy(tgt, T, "harmonic")
    hts = free_energy(tgt, T, "H-TS")
    assert ha["available"] and hts["available"], (ha.get("message"), hts.get("message"))
    assert abs(ha["G_eV_per_atom"][0] - hts["G_eV_per_atom"][0]) < 1e-2


def test_cache_is_reused_and_invalidated_by_config(ag_au_cu):
    _, tgt = ag_au_cu
    ph = PhaseDir(tgt)
    before = os.path.getmtime(ph.elastic_json)
    assert run_step("elastic", tgt, device="cpu")
    assert os.path.getmtime(ph.elastic_json) == before                    # fresh -> not recomputed
    cfg.elastic.strain = cfg.elastic.strain * 2
    assert not ledger.is_fresh(ph, "elastic")
    cfg.elastic.strain = cfg.elastic.strain / 2
    assert ledger.is_fresh(ph, "elastic")


def test_born_failure_does_not_stop_other_gates(ag_au_cu):
    root, _ = ag_au_cu
    d = put(root, "Cu_bcc", "Im-3m", bulk("Cu", "bcc", a=2.87, cubic=True))
    r = run(d, gates=["mechanical", "vibrational"])
    assert r["mechanical"]["status"] == "fail" and r["overall"] == "fail"
    assert r["vibrational"] is not None and r["vibrational"]["status"] != "missing"   # still evaluated
    assert r["skipped"] == ["structural_transition", "thermodynamic"] and "stopped_at" not in r


def test_immiscible_agcu_sits_above_the_hull_and_decomposes(tmp_path):
    root = str(tmp_path)
    _apply(root)
    put(root, "Ag", "Fm-3m", bulk("Ag", "fcc", a=4.09, cubic=True))
    put(root, "Cu", "Fm-3m", bulk("Cu", "fcc", a=3.61, cubic=True))
    x = bulk("Cu", "fcc", a=3.85, cubic=True)
    x.set_chemical_symbols(["Cu", "Ag", "Ag", "Cu"])
    t = put(root, "AgCu", "P4-mmm", x)
    cfg.hull.temperatures = [0.0, 300.0, 600.0]
    r = run(t, gates=["thermodynamic"])["thermodynamic"]
    assert r["status"] == "warn" and 0.010 < r["e_hull_at_T_eV"] < 0.050   # EMT Ag-Cu mixing is endothermic
    assert set(r["decomposition"]) == {"Ag/Fm-3m", "Cu/Fm-3m"}
    assert sum(r["decomposition"].values()) == pytest.approx(1.0)


def test_perturbative_step_adds_diagnostics_without_touching_gates(ag_au_cu):
    pytest.importorskip("phono3py")
    root, _ = ag_au_cu
    d = put(root, "Cu", "Fm-3m", bulk("Cu", "fcc", a=3.61, cubic=True))
    p = cfg.perturbative
    p.supercell, p.kappa_mesh_length_A, p.temperatures = (2, 2, 2), 25.0, [100.0, 300.0]
    p.ratio_warn = 1e-6                                                    # force the flag
    gates = ["mechanical", "vibrational"]
    screen(d, "post_md", operating_T=300.0, device="cpu", gates=gates)
    assert run_step("perturbative", d, device="cpu")
    r = evaluate(d, operating_T=300.0, gates=gates, save_figure=False)
    assert r["perturbative"]["T_K"] == 300.0 and r["perturbative"]["kappa_W_mK"] > 0
    assert any("perturbative" in f for f in r["flags"])
    assert r["mechanical"]["status"] == "ok" and r["vibrational"]["status"] != "fail"  # verdicts unaffected
    assert os.path.exists(os.path.join(PhaseDir(d).perturbative_dir, "perturbative.json"))
    screen(d, "post_md", operating_T=300.0, device="cpu", gates=gates, compute=False)
    assert evaluate(d, operating_T=300.0, gates=gates, save_figure=False)["perturbative"]["T_K"] == 300.0   # cached result stays
