"""Vibrational model H-TS (heatup.analyze.hts) and the 0K -> H-TS -> TI cascade (heatup.cascade).

The reference is exact: ions that move independently in a given potential have a classical free energy that is a
one-dimensional integral.  Their MD goes through the package's own VDOS code."""
import json
import os

import numpy as np
import pytest

from heatup import cfg, override
from heatup import cascade
from heatup.analyze import hts
from heatup.analyze.terms import f_vib_classical, f_vib_quantum
from heatup.core import contributions, ledger
from heatup.core.config import KB_EV, KB_MEV

HBAR = 0.6582119569            # eV fs
ACC = 0.00964853322            # (eV/A)/amu -> A/fs^2
MASS = 7.0                     # amu (Li)


# ---------------------------------------------------------------------------------------------------------------- model ions

def _ions(U, dU, T, half, n=400, steps=16000, dt=1.0, every=4, gamma=0.001, seed=0):
    """Langevin MD of n independent ions in U(x) + U(y) + U(z).  ``(TrajData, <U> of the cell, exact F_classical per ion)``."""
    from heatup.analyze.trajectory import TrajData
    rng, kT = np.random.default_rng(seed), KB_EV * T
    grid = np.linspace(-half, half, 20001)
    boltz = np.exp(-(U(grid) - U(grid).min()) / kT)
    cdf = np.cumsum(boltz)
    x = np.interp(rng.uniform(size=(n, 3)), cdf / cdf[-1], grid)                     # canonical start: no equilibration needed
    s = np.sqrt(kT / MASS * ACC)
    v = s * rng.normal(size=(n, 3))
    f = -dU(x) / MASS * ACC
    c1 = np.exp(-gamma * dt)
    c2 = np.sqrt(1 - c1 * c1)
    mom, frac, epot, L = [], [], [], 1000.0
    for i in range(steps):
        v += 0.5 * dt * f
        x = x + 0.5 * dt * v
        v = c1 * v + c2 * s * rng.normal(size=v.shape)
        x = x + 0.5 * dt * v
        f = -dU(x) / MASS * ACC
        v += 0.5 * dt * f
        if i % every == 0:
            mom.append(v * MASS / np.sqrt(ACC))                                       # ASE units: p^2 / 2m in eV
            frac.append(x / L)
            epot.append(U(x).sum())
    lam = np.sqrt(2 * np.pi) * HBAR / np.sqrt(MASS * kT / ACC)                        # thermal wavelength (A)
    F = -3 * kT * np.log(np.trapezoid(np.exp(-U(grid) / kT), grid) / lam)
    td = TrajData(frac=np.array(frac), cell=np.tile(np.eye(3) * L, (len(frac), 1, 1)), mom=np.array(mom), masses=np.full(n, MASS),
                  symbols=["Li"] * n, epot=np.array(epot), stress=None, dt_fs=dt * every, T_target=T, n_equil=0)
    return td, float(np.mean(epot)), F


def _compare(U, dU, T, half, E0=0.0):
    """Errors (meV per ion) of H-TS and of the old formula (MD phonons in the harmonic free energy), and the soft weight."""
    from heatup.analyze.trajectory import compute_vdos
    from heatup.analyze.vibrations import framework_zero_fraction
    td, epot, F = _ions(U, dU, T, half)
    v = compute_vdos(td)
    om, w = v["modes"].physical()
    n = td.n_atoms
    new = hts.h_minus_ts(epot, n, T, om, w, n_dof=3 * n)["G_classical"]               # walls fix the centre of mass: 3N
    old = 3 * E0 + float(f_vib_classical(om, w * 3 / w.sum(), T)[0])
    return 1e3 * (new - F), 1e3 * (old - F), framework_zero_fraction(v, 2.0, [])[1]["Li"]


K = MASS * (0.030 / HBAR) ** 2 / ACC                                                   # hw = 30 meV
harmonic = (lambda x: 0.5 * K * x * x, lambda x: K * x)
stiffening = (lambda x: 0.5 * K * x * x + 0.5 * K * x ** 4, lambda x: K * x + 2 * K * x ** 3)


def _periodic(barrier, a=2.5):
    q = 2 * np.pi / a
    return (lambda x: 0.5 * barrier * (1 - np.cos(q * x)), lambda x: 0.5 * barrier * q * np.sin(q * x))


def test_vibrating_ions_h_minus_ts_is_right_and_the_old_formula_is_not():
    bias, bias_old, soft = _compare(*harmonic, 600.0, 4.0)
    assert abs(bias) < 4 and abs(bias - bias_old) < 1.0 and soft < 0.005               # harmonic: both agree (finite-length bias only)
    new, old, _ = _compare(*stiffening, 600.0, 4.0)
    # the spectrum's bias is common to every phase and cancels in a hull: compare beyond it
    assert abs(new - bias) < 2.0
    assert old - bias_old > 4.0


def test_site_unstable_at_0K_is_usable():
    """Double well, relaxed on the saddle (imaginary harmonic branch): the old formula keeps the saddle energy, H-TS does not."""
    B, d = 0.04, 0.35
    U, dU = (lambda x: B * ((x / d) ** 2 - 1) ** 2), (lambda x: 4 * B * x / d ** 2 * ((x / d) ** 2 - 1))
    new, old, _ = _compare(U, dU, 600.0, 4.0, E0=B)
    assert old > 120 and 0 < new < 0.5 * old


def test_hopping_ions_are_wrong_and_caught():
    ok, _, soft_ok = _compare(*_periodic(0.50), 600.0, 1.25)
    bad, _, soft_bad = _compare(*_periodic(0.15), 600.0, 1.25)
    assert abs(ok) < 8 and soft_ok < cfg.gates.hts_soft_frac                            # rare hops: usable, not flagged
    assert bad < -20 and soft_bad > cfg.gates.hts_soft_frac                             # flowing: too stable, flagged


# --------------------------------------------------------------------------------------------------------------- pure formulas

def test_harmonic_crystal_is_exact():
    om, w, n, E0 = np.array([8.0, 15.0, 40.0]), np.ones(3), 50, -3.2
    for T in (100.0, 900.0):
        r = hts.h_minus_ts(n * E0 + 0.5 * (3 * n - 3) * KB_EV * T, n, T, om, w)
        assert r["G"] == pytest.approx(E0 + f_vib_quantum(om, w, T)[0], abs=1e-12)
        assert r["G_classical"] == pytest.approx(E0 + f_vib_classical(om, w, T)[0], abs=1e-12)
        assert r["H"] - r["TS"] == pytest.approx(r["G_classical"]) and r["H"] == pytest.approx(E0 + 3 * KB_EV * T)


def test_consistency_sees_an_entropy_error_that_grows_with_T():
    T = np.array([300.0, 600.0, 900.0])
    H = 3 * KB_EV * T
    G = np.array([f_vib_classical([20.0], [3.0], t)[0] for t in T])
    assert np.abs(hts.consistency(T, H, G)).max() < 1e-12
    wrong = G - np.array([0.0, 0.02, 0.08])                                             # hopping: more and more too stable
    assert hts.consistency(T, H, wrong)[0] == pytest.approx(-0.02) and hts.consistency(T, H, wrong)[1] < -0.04


def test_old_names_mean_h_minus_ts_and_are_no_conflict():
    for old in ("VDOS", "anharmonic", "H-TS"):
        cfg.terms.vibrational = old
        assert contributions.resolve()["vibrational"] == "H-TS"
        assert ledger.gate_steps("thermodynamic", old) == ("md",)
    old = ledger.Plan(steps=["relax"], options={"terms.vibrational": "anharmonic"})
    assert ledger.plan_conflicts(old, ["relax"], {"terms.vibrational": "H-TS"}) == {}
    assert ledger.plan_conflicts(old, ["relax"], {"terms.vibrational": "harmonic"}) != {}


# ----------------------------------------------------------------------------------------------------------------- the hull

def _relaxed(root, formula, atoms, e):
    """A phase folder with a finished relaxation of energy *e* (eV/atom)."""
    import shutil
    from heatup.prepare.phases import write_phase
    p = write_phase(str(root), formula, "x", atoms)
    os.makedirs(p.relax_dir, exist_ok=True)
    shutil.copy(p.poscar, p.contcar)
    json.dump({"converged": True, "energy_eV_per_atom": e, "enthalpy_eV_per_atom": e, "calculator": "t"}, open(p.energy_json, "w"))
    return p


def test_hull_does_not_decide_what_the_model_cannot(tmp_path, monkeypatch):
    from heatup.analyze import hull as H
    from heatup.prepare.phases import fcc, l1_2
    cfg.phases.database_root = str(tmp_path)
    cfg.hull.temperatures = [0, 300, 600]
    cfg.terms.vibrational = "H-TS"
    t = _relaxed(tmp_path, "Cu3Au", l1_2("Cu", "Au", 3.75), 0.2)                         # 200 meV/atom above Cu + Au
    _relaxed(tmp_path, "Cu", fcc("Cu", 3.6), 0.0)
    _relaxed(tmp_path, "Au", fcc("Au", 4.1), 0.0)
    G = {"Cu3Au/x": 0.2, "Cu/x": 0.0, "Au/x": 0.0}
    why: dict = {}
    monkeypatch.setattr(H, "free_energy", lambda p, T, m=None: (
        {"available": True, "G_eV_per_atom": np.full(len(T), G[H.PhaseDir.of(p).tag]), "flags": [], "contributions": {}}
        if H.PhaseDir.of(p).tag in G else {"available": False, "message": "melted"}))
    monkeypatch.setattr(hts, "unreliable", lambda p, T: why.get(H.PhaseDir.of(p).tag, []))
    assess = lambda: H.assess_thermodynamic_stability(t, operating_T=600.0)

    r = assess()
    assert r["status"] == "fail" and r["undecided"] == [] and r["e_hull_at_T_eV"] == pytest.approx(0.2)
    why["Cu/x"] = ["Cu diffuses"]                                                        # a decomposition product flows
    assert assess()["status"] == "warn" and "use the model TI" in assess()["message"]
    why.clear()
    G["Cu3Au/x"] = -0.1
    assert assess()["status"] == "ok"
    why["Cu3Au/x"] = ["Cu diffuses"]                                                     # the target flows: not "stable" either
    assert assess()["status"] == "warn" and assess()["undecided"] == ["Cu3Au/x: Cu diffuses"]
    why.clear()
    del G["Au/x"]                                                                        # an element without a free energy
    r = assess()
    assert r["available"] and r["left_out"] == ["Au/x"] and r["status"] == "warn" and "0 K enthalpy" in r["undecided"][0]


# -------------------------------------------------------------------------------------------------------------------- cascade

def hull(e, undecided=(), left_out=(), available=True):
    return {"available": available, "e_hull_eV": e, "undecided": list(undecided), "left_out": list(left_out), "message": "no MD"}


@pytest.mark.parametrize("level, h, last, want", [
    ("0K", hull(0.15), False, "reject"), ("0K", hull(0.08), False, "pass"),
    ("H-TS", hull(0.08), False, "reject"), ("H-TS", hull(0.03), False, "pass"), ("H-TS", hull(-0.02), False, "pass"),
    ("H-TS", hull(0.30, ["Li diffuses"]), False, "pass"), ("H-TS", hull(-0.30, ["Li diffuses"]), True, "inconclusive"),
    ("TI", hull(0.005), True, "accept"), ("TI", hull(0.04), True, "inconclusive"), ("TI", hull(0.12), True, "reject"),
    ("TI", hull(0.005, left_out=["X/a"]), True, "inconclusive"), ("TI", hull(0.12, left_out=["X/a"]), True, "reject"),
    ("TI", hull(None, available=False), True, "missing"),
])
def test_decide(level, h, last, want):
    assert cascade.decide(level, h, last)[0] == want


def test_flow_through_the_levels(tmp_path, monkeypatch):
    d = str(tmp_path / "M" / "a")
    os.makedirs(d)
    run = lambda **h: (monkeypatch.setattr(cascade, "_hull", lambda p, level, T, w: h[level.replace("-", "").replace("0K", "zero")]),
                       cascade.assess_cascade(d, 600.0, levels=["0K", "H-TS", "TI"]))[1]
    r = run(zero=hull(0.2))
    assert (r["verdict"], r["decided_by"], len(r["levels"])) == ("reject", "0K", 1)
    r = run(zero=hull(0.05), HTS=hull(0.2, ["Li diffuses"]), TI=hull(-0.01))           # H-TS would reject it wrongly
    assert (r["verdict"], r["decided_by"]) == ("accept", "TI")
    r = run(zero=hull(0.05), HTS=hull(0.02), TI=hull(None, available=False))
    assert (r["verdict"], r["decided_by"], r["needs"]) == ("inconclusive", None, "TI")
    assert json.load(open(os.path.join(d, "stability", "cascade.json")))["needs"] == "TI"
    assert cascade.cascade_rows([r])[0]["H-TS (meV)"] == 20.0


def test_levels_are_checked():
    assert cascade.check_levels(["TI"]) == ["TI"] and cascade.check_levels() == ["0K", "H-TS", "TI"]
    for bad in (["TI", "0K"], ["0K", "0K"], ["QHA"], [], ["TI", "TI_quantum"]):
        with pytest.raises(ValueError):
            cascade.check_levels(bad)


# ----------------------------------------------------------------------------------------------------------------- end to end

@pytest.mark.slow
def test_cascade_end_to_end_emt(tmp_path, monkeypatch):
    """Cu3Au (stable) and a strained-composition loser against Cu and Au, every level computed with EMT."""
    pytest.importorskip("phonopy")
    from heatup.prepare.phases import fcc, l1_2, write_phase
    monkeypatch.chdir(tmp_path)
    cfg.calc.backend, cfg.calc.device = "emt", "cpu"
    cfg.phases.database_root, cfg.phases.candidates_root, cfg.phases.sources = "database", "candidates", ["database", "candidates"]
    cfg.md.n_steps, cfg.md.nblock, cfg.md.min_cell_A, cfg.md.timestep_fs = 4000, 5, 7.0, 2.0
    cfg.analysis.equil_ps, cfg.analysis.block_ps = 2.0, 1.0
    cfg.ti.min_cell_A, cfg.ti.npt_steps, cfg.ti.equil_steps = 7.0, 3000, 2000
    cfg.ti.switch_equil_steps, cfg.ti.switch_steps, cfg.ti.spring_equil_steps = 500, 3000, 500
    write_phase("candidates", "Cu3Au", "L1_2", l1_2("Cu", "Au", 3.75))
    write_phase("candidates", "Cu", "Fm-3m", fcc("Cu", 3.61))
    write_phase("candidates", "Au", "Fm-3m", fcc("Au", 4.08))
    target = ["candidates/Cu3Au/L1_2"]

    # a limit nothing passes: the cascade stops after the relaxations
    with override(**{"cascade.reject_0K_eV": -1.0}):
        r = cascade.screen_cascade(target, operating_T=400.0)[0]
    assert (r["verdict"], r["decided_by"]) == ("reject", "0K") and not os.path.exists("database/Cu3Au/L1_2/md/400K/md.json")

    r = cascade.screen_cascade(target, operating_T=400.0, out_dir="out")[0]
    e = {lv["level"]: lv["e_hull_eV"] for lv in r["levels"]}
    print(r["reason"], e)
    assert r["verdict"] == "accept" and r["decided_by"] == "TI" and set(e) == {"0K", "H-TS", "TI"}
    assert abs(e["H-TS"] - e["TI"]) < 0.005                                              # an ordinary solid: the cheap level agrees
    assert os.path.exists("out/cascade.csv")
    stamp = os.path.getmtime("database/Cu/Fm-3m/ti/frenkel_ladd.json")
    assert cascade.screen_cascade(target, operating_T=400.0)[0]["verdict"] == "accept"   # rerun: nothing recomputed
    assert os.path.getmtime("database/Cu/Fm-3m/ti/frenkel_ladd.json") == stamp
    # any level alone, from what is on disk
    for lv in ("0K", "H-TS", "TI"):
        assert cascade.assess_cascade("database/Cu3Au/L1_2", 400.0, levels=[lv])["decided_by"] == lv
