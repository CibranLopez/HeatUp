"""heatup.validation (notebook 04): measured data, structures, and the finite-size terms the comparison depends on."""
import numpy as np
import pytest

from heatup import cfg
from heatup import validation as V
from heatup.analyze import hts
from heatup.analyze.terms import f_vib_classical, md_dof
from heatup.core.config import KB_EV
from heatup.core.layout import spacegroup


def test_references_reproduce_their_sources():
    d = V.REFERENCES["MgO"].dG([1000.0, 1250.0])[0]
    assert d[0] == pytest.approx(-49.262 * V.KJ_MOL / 2, abs=1e-6)                       # JANAF row: -[G-H]/T at 1000 K
    assert d[1] == pytest.approx(-1250 * 57.06e-3 * V.KJ_MOL / 2, abs=0.3)                # between rows
    for k, r in V.REFERENCES.items():                                                    # dG/dT at 298 K is minus the entropy
        s = -(r.dG([300.15])[0] - r.dG([298.15])[0])[0] / 2.0 * r.atoms_per_formula / V.KJ_MOL * 1e3
        assert s == pytest.approx(r.S298, abs=0.2), k
        assert np.isnan(r.dG([r.T_max + 50])).all()                                      # measurements are not extrapolated
    mid, lo, hi = V.REFERENCES["HfO2"].dG([1000.0])
    assert hi[0] - lo[0] == pytest.approx((59.33 - 56.15) * V.KJ_MOL / 3, rel=1e-6) and lo[0] < mid[0] < hi[0]


@pytest.mark.parametrize("name, sg, atoms", [("MgO/rocksalt", 225, 8), ("HfO2/monoclinic", 14, 12), ("HfO2/tetragonal", 137, 6),
                                             ("Cu/fcc", 225, 4)])
def test_structures(name, sg, atoms):
    a = V.CASES[name].build()
    assert len(a) == atoms and spacegroup(a)[0] == sg
    assert V.CASES[name].T_ref in V.CASES[name].temperatures


def test_cell_size_does_not_enter_a_harmonic_crystal():
    """<E_pot> of an NPT run holds kT/2 per atomic mode (3N - 3) and per strain component (6): G per atom must not depend on N."""
    om, w, T = np.array([10.0, 25.0, 60.0]), np.ones(3), 1200.0
    exact = -5.0 + f_vib_classical(om, w, T)[0]
    for n in (32, 1000):
        epot = -5.0 * n + 0.5 * (3 * n - 3 + 6) * KB_EV * T
        assert hts.h_minus_ts(epot, n, T, om, w, n_dof=md_dof(n, 6))["G_classical"] == pytest.approx(exact, abs=1e-12)
    assert abs(hts.h_minus_ts(-5.0 * 32 + 0.5 * 99 * KB_EV * T, 32, T, om, w)["G_classical"] - exact) > 0.005      # forgotten: 10 meV


def test_prepare_plans_both_methods(tmp_path):
    cfg.phases.database_root = str(tmp_path)
    p, t = V.prepare(["MgO/rocksalt", "HfO2/tetragonal"], {"MgO/rocksalt": [1000]})
    from heatup.core import ledger
    plan = ledger.read_plan(p)
    assert plan.steps == ["relax", "md", "frenkel_ladd"] and plan.md_temperatures_K == [300.0, 1000.0]
    assert plan.options["ti.T_ref"] == 300.0 and ledger.read_plan(t).options["ti.T_ref"] == 1500.0
    cfg.md.min_cell_A = cfg.ti.min_cell_A = 10.0
    c = V.cost(["MgO/rocksalt", "HfO2/monoclinic"])
    assert c[0]["MD runs"] == 8 and [r["MD atoms"] for r in c] == [216, 96]


def test_largest_errors_keeps_the_sign_of_the_largest_magnitude():
    from heatup.validation import ERRORS, largest_errors
    m, p = ERRORS
    rows = [{"phase": "MgO", m: -1.0, p: 2.0}, {"phase": "MgO", m: 3.0, p: None}, {"phase": "Cu", m: -5.0, p: None}]
    t = largest_errors(rows)
    assert list(t.index) == ["MgO", "Cu"]
    assert t.loc["MgO", m] == 3.0 and t.loc["MgO", p] == 2.0 and t.loc["Cu", m] == -5.0
    assert t.loc["Cu", p] != t.loc["Cu", p]                      # no value: NaN

