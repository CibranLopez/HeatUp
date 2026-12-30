"""Thermodynamic integration (heatup.analyze.ti / heatup.compute.ti): analytic checks, no MLIP."""
import os

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from heatup.analyze import ti
from heatup.core.config import KB_EV, cfg

HBAR = ti.HBAR_EV_S


def _omega(k, m):
    return np.sqrt(k / m * ti.EV_PER_A2_AMU_TO_S2)


def test_switching_lambda_ends():
    assert ti.switching_lambda(0.0) == 0.0
    assert abs(ti.switching_lambda(1.0) - 1.0) < 1e-12
    t = np.linspace(0, 1, 101)
    assert np.all(np.diff(ti.switching_lambda(t)) >= -1e-12)


def test_einstein_equal_masses():
    n, k, m, T = 20, 3.0, 50.0, 500.0
    F = ti.einstein_free_energy(np.full(n, m), np.full(n, k), T)
    kT = KB_EV * T
    assert F == pytest.approx(3 * (n - 1) * kT * np.log(HBAR * _omega(k, m) / kT), rel=1e-10)


def test_einstein_reference_forces_are_gradient():
    rng = np.random.default_rng(0)
    n = 7
    ref = ti.EinsteinReference(rng.normal(size=(n, 3)), rng.uniform(1, 5, n), rng.uniform(10, 100, n))
    pos = ref.r0 + 0.1 * rng.normal(size=(n, 3))
    e, f = ref.energy_forces(pos)
    h = 1e-6
    for i, a in [(0, 0), (3, 2), (6, 1)]:
        p = pos.copy(); p[i, a] += h
        e1, _ = ref.energy_forces(p)
        assert -(e1 - e) / h == pytest.approx(f[i, a], abs=1e-4)
    e2, _ = ref.energy_forces(pos + 3.0)                     # translation invariant
    assert e2 == pytest.approx(e)


def test_gibbs_helmholtz_harmonic_exact():
    """Classical harmonic crystal: H = E0 + 3kT (per atom, large N) -> G = E0 + 3kT ln(hbar w / kT) everywhere."""
    E0, k, m = -3.5, 4.0, 60.0
    hw = HBAR * _omega(k, m)
    G = lambda T: E0 + 3 * KB_EV * T * np.log(hw / (KB_EV * T))
    Tn = np.array([0.0, 300.0, 500.0, 800.0, 1200.0])
    Hn = E0 + 3 * KB_EV * Tn
    T_out = np.array([0.0, 10.0, 150.0, 300.0, 650.0, 1200.0])
    out = ti.gibbs_helmholtz(300.0, G(300.0), Tn, Hn, T_out)
    assert out[0] == pytest.approx(E0)
    np.testing.assert_allclose(out[1:], G(T_out[1:]), atol=1e-10)
    with pytest.raises(ValueError):
        ti.gibbs_helmholtz(300.0, G(300.0), Tn, Hn, [1500.0])


def test_heat_capacity_flag():
    Tn = np.array([0, 300, 400, 500, 600.0])
    Hn = 3 * KB_EV * Tn
    Hn[3:] += 0.05                                           # latent heat between 400 and 500 K
    fl = ti.heat_capacity_flags(Tn, Hn, 2.0)
    assert not ti.heat_capacity_flags(Tn[:3], Hn[:3], 2.0)
    assert len(fl) == 1 and "400" in fl[0]


class _Springs(Calculator):
    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, ref):
        super().__init__()
        self.ref = ref

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        e, f = self.ref.energy_forces(self.atoms.positions)
        self.results = {"energy": e, "free_energy": e, "forces": f}


def test_switching_recovers_exact_free_energy_difference():
    """Switch between two Einstein crystals (different springs, two masses): W gives F_E(k1) - F_E(k2) exactly."""
    from heatup.compute import ti as cti
    rng = np.random.default_rng(1)
    n, T = 16, 600.0
    masses = np.where(np.arange(n) % 2, 16.0, 91.0)
    pos = rng.uniform(0, 8, (n, 3))
    atoms = Atoms("Zr8O8", positions=pos, cell=[8, 8, 8], pbc=True)
    atoms.set_masses(masses)
    k_pot = np.where(np.arange(n) % 2, 6.0, 9.0)            # the "potential"
    k_ref = np.where(np.arange(n) % 2, 3.5, 12.0)           # the reference springs
    potential = _Springs(ti.EinsteinReference(pos, k_pot, masses))
    ref = ti.EinsteinReference(pos, k_ref, masses)
    exact = ti.einstein_free_energy(masses, k_ref, T) - ti.einstein_free_energy(masses, k_pot, T)
    with cfg.override(**{"ti.switch_equil_steps": 2000, "ti.switch_steps": 6000, "ti.spring_equil_steps": 2000,
                         "ti.T_tau_fs": 50.0, "md.timestep_fs": 1.0}):
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
        MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=rng)
        res = [cti._cycle(atoms, potential, ref, T, rng, lambda m: None, i) for i in range(4)]
    est = ti.frenkel_ladd_estimate([r["W_forward_eV"] for r in res], [r["W_backward_eV"] for r in res])
    assert est["dF_eV"] / n == pytest.approx(exact / n, abs=2e-3)       # 2 meV/atom
    assert abs(est["dissipation_eV"] / n) < 2e-3


@pytest.mark.slow
def test_emt_cu_anchors_are_thermodynamically_consistent(tmp_path):
    """EMT Cu: G(50 K) equals the classical harmonic value, and an anchor at 200 K agrees with the 100 K anchor
    integrated by Gibbs-Helmholtz (independent Frenkel-Ladd runs, H from the anchors' own NPT runs).  ~10 min."""
    import shutil
    from heatup.analyze.thermo import load_harmonic
    from heatup.compute.runtime import run_step
    from heatup.compute.ti import run_frenkel_ladd
    from heatup.prepare.phases import fcc, write_phase
    cfg.calc.backend = "emt"
    cfg.ti.min_cell_A, cfg.ti.timestep_fs, cfg.ti.n_repeats = 10.0, 2.0, 1
    cfg.ti.npt_steps, cfg.ti.equil_steps, cfg.ti.switch_equil_steps = 6000, 4000, 2000
    cfg.ti.switch_steps, cfg.ti.spring_equil_steps = 10000, 1000
    ph = write_phase(str(tmp_path / "a"), "Cu", "Fm-3m", fcc("Cu", 3.61))
    assert run_step("relax", ph, device="cpu", isolated=False) and run_step("harmonic", ph, device="cpu", isolated=False)
    res = {}
    for T in (50.0, 100.0, 200.0):
        d = tmp_path / f"T{int(T)}" / "Cu" / "Fm-3m"
        shutil.copytree(ph.path, d)
        cfg.ti.T_ref = T
        run_frenkel_ladd(str(d), force=True)
        res[T] = ti.load_frenkel_ladd(str(d))
        assert res[T]["valid"]
    om, w = load_harmonic(ph)["modes"].physical()
    e0 = float(ph.energy()["enthalpy_eV_per_atom"])
    assert res[50.0]["G_ref_eV_per_atom"] == pytest.approx(e0 + ti.classical_harmonic(om, w, [50.0])[0], abs=3e-4)
    Tn = [0.0, 50.0, 100.0, 200.0]
    Hn = [e0] + [res[t]["H_ref_eV_per_atom"] for t in Tn[1:]]
    pred = ti.gibbs_helmholtz(100.0, res[100.0]["G_ref_eV_per_atom"], Tn, Hn, [200.0])[0]
    assert res[200.0]["G_ref_eV_per_atom"] == pytest.approx(pred, abs=5e-4)


def test_smooth_enthalpy_poly_recovers_cubic():
    T = np.array([0, 100, 300, 500, 700, 900.0])
    H = 1.0 + 2e-4 * T + 3e-8 * T ** 2 + 1e-12 * T ** 3
    Tg, Hg = ti.smooth_enthalpy(T, H, "poly", 3)
    assert Tg[0] == 0 and Tg[-1] == 900 and np.allclose(Hg, 1.0 + 2e-4 * Tg + 3e-8 * Tg ** 2 + 1e-12 * Tg ** 3)
    assert ti.smooth_enthalpy(T, H, "linear")[0] is not None


# --- phonons of the MD as the reference ---------------------------------------------------------------------------------

def _lattice(reps=(3, 3, 2), masses=(20.0, 60.0), k1=4.0, k2=1.5, seed=0):
    """Two atoms per cell, random springs between neighbours: exact force constants (N x N x 3 x 3 as a 3N matrix)."""
    rng = np.random.default_rng(seed)
    nb, nc = len(masses), int(np.prod(reps))
    n = nb * nc
    idx = np.arange(n).reshape(*reps, nb)
    Phi = np.zeros((3 * n, 3 * n))

    def bond(i, j, K):
        for a, b, s in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
            Phi[3 * a:3 * a + 3, 3 * b:3 * b + 3] += s * (K if (a, b) != (j, i) else K.T)

    def spring(k):
        A = rng.normal(size=(3, 3))
        return k * (np.eye(3) + 0.1 * (A + A.T))

    Ks = [spring(k1)] + [spring(k2) for _ in range(6)]
    for c in np.ndindex(*reps):
        bond(idx[c][0], idx[c][1], Ks[0])
        for a in range(3):
            c2 = tuple((c[b] + (b == a)) % reps[b] for b in range(3))
            bond(idx[c][1], idx[c2][0], Ks[1 + a])
            bond(idx[c][0], idx[c2][0], Ks[4 + a])
    return Phi, np.tile(masses, nc), reps


def _canonical(Phi, m, T, ns, rng):
    """Exact canonical frames of the harmonic crystal *Phi* (centre of mass at rest): displacements, forces, energies."""
    n = len(m)
    sq = np.repeat(np.sqrt(m), 3)
    lam, W = np.linalg.eigh(Phi / np.outer(sq, sq))
    q = rng.normal(size=(ns, 3 * n - 3)) * np.sqrt(KB_EV * T / lam[3:])
    u = (q @ W[:, 3:].T) / sq
    return u.reshape(ns, n, 3), -(u @ Phi).reshape(ns, n, 3), 0.5 * ((u @ Phi) * u).sum(1), lam[3:]


def test_phonon_reference_recovers_a_harmonic_crystal():
    Phi, m, reps = _lattice()
    T, rng = 400.0, np.random.default_rng(1)
    u, f, e, lam = _canonical(Phi, m, T, 60, rng)
    eq = rng.normal(size=(len(m), 3))
    ref = ti.fit_phonon_reference(u + eq, f, m, reps, T, shrink=0.0)
    np.testing.assert_allclose(ref.displacements(eq), 0.0, atol=1e-8)                    # equilibrium found, not only the mean
    assert ref.n_raised == 0
    kT = KB_EV * T
    exact = kT * np.log(HBAR * np.sqrt(lam * ti.EV_PER_A2_AMU_TO_S2) / kT).sum()
    assert ref.free_energy(T) == pytest.approx(exact, abs=1e-8)
    e1, f1 = ref.energy_forces(ref.r0 + u[0])
    assert e1 == pytest.approx(e[0], abs=1e-8)
    np.testing.assert_allclose(f1, f[0], atol=1e-7)
    assert ref.energy_forces(ref.r0 + u[0] + 2.5)[0] == pytest.approx(e1)              # translation invariant


def test_phonon_reference_forces_are_gradient_and_modes_positive_when_undersampled():
    """Noisy forces of a double-well character: some fitted modes are negative and must be raised, not kept."""
    Phi, m, reps = _lattice(k2=0.2)
    T, rng = 300.0, np.random.default_rng(2)
    u, f, _, _ = _canonical(Phi, m, T, 30, rng)
    f = f + 1.5 * rng.normal(size=f.shape)
    ref = ti.fit_phonon_reference(u, f - f.mean(1, keepdims=True), m, reps, T, shrink=0.0)
    assert ref.n_raised > 0 and ref.frequencies_meV().min() > 0 and len(ref.frequencies_meV()) == 3 * len(m) - 3
    pos = ref.r0 + 0.05 * rng.normal(size=ref.r0.shape)
    e, g = ref.energy_forces(pos)
    np.testing.assert_allclose(g.sum(0), 0.0, atol=1e-10)
    h = 1e-5
    for i, a in [(0, 0), (5, 2), (20, 1)]:
        p, q = pos.copy(), pos.copy()
        p[i, a] += h
        q[i, a] -= h
        assert -(ref.energy_forces(p)[0] - ref.energy_forces(q)[0]) / (2 * h) == pytest.approx(g[i, a], abs=1e-6)


def test_large_cells_get_enough_frames():
    assert ti.sampling(5000, 5, 2) == (5000, 5) and ti.sampling(5000, 5, 83) == (5000, 5)            # small cells: as asked
    for nb in (84, 150, 400, 420, 1000):
        steps, stride = ti.sampling(5000, 5, nb)
        assert stride < 5 and steps >= 5000 and len(range(0, steps, stride)) >= 6 * nb


def test_choose_reference():
    Phi, m, reps = _lattice()
    T, rng = 400.0, np.random.default_rng(3)
    sym = np.tile(["Mg", "Ni"], len(m) // 2)
    u, f, e, _ = _canonical(Phi, m, T, 80, rng)
    ref, info = ti.choose_reference(u, f, e, m, sym, reps, T)                                        # the default
    assert ref.kind == info["used"] == info["requested"] == "phonons" and info["sd_phonons_kT"] < 0.2 * info["sd_einstein_kT"]
    ref, info = ti.choose_reference(u, f, e, m, sym, reps, T, "auto")
    assert ref.kind == "phonons" and info["sd_phonons_kT"] < 0.2 * info["sd_einstein_kT"]
    ref, info = ti.choose_reference(u, f, e, m, sym, reps, T, "einstein")
    assert ref.kind == "einstein" and info["sd_phonons_kT"] is None
    bad = rng.normal(size=f.shape) * 20                                                              # useless forces
    ref, info = ti.choose_reference(u, bad, e, m, sym, reps, T, "auto")
    assert ref.kind == "einstein" and "not closer" in info["note"]
    assert ti.choose_reference(u, bad, e, m, sym, reps, T)[0].kind == "phonons"                      # asked for: kept
    ref, info = ti.choose_reference(u[:16], f[:16], e[:16], m, sym, reps, T)                         # enough for all frames, not for half
    assert ref.kind == "phonons" and info["sd_phonons_kT"] is None and "unseen" in info["note"]
    with pytest.raises(ValueError, match="no phonon reference"):                                     # too few frames: said, not replaced
        ti.choose_reference(u[:8], f[:8], e[:8], m, sym, reps, T)
    assert ti.choose_reference(u[:8], f[:8], e[:8], m, sym, reps, T, "auto")[0].kind == "einstein"
    with pytest.raises(ValueError):
        ti.choose_reference(u, f, e, m, sym, reps, T, "debye")


def test_phonons_by_default_also_for_a_large_cell(tmp_path):
    """EMT, 108 atoms without a smaller repeating cell and a run too short for them: more frames, still phonons."""
    from ase.build import bulk
    from heatup.compute import ti as cti
    from heatup.compute.calculator import build_calculator
    from heatup.core.config import TiCfg, override
    assert TiCfg().reference == "phonons"
    with override(**{"calc.backend": "emt", "ti.equil_steps": 1200, "md.timestep_fs": 2.0}):
        a = bulk("Cu", cubic=True).repeat(3)
        a.symbols[0] = "Au"
        a.calc = build_calculator("cpu", material="Cu107Au")
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
        rng = np.random.default_rng(0)
        MaxwellBoltzmannDistribution(a, temperature_K=300.0, rng=rng)
        d = cti._reference(a, 300.0, rng, lambda m: None, (1, 1, 1))
    assert d["ref"].kind == "phonons" and d["info"]["sd_phonons_kT"] < d["info"]["sd_einstein_kT"], d["info"]


def test_old_anchor_stays_valid_with_the_new_default(tmp_path, monkeypatch):
    """An anchor recorded before ``ti.reference`` existed is not recomputed (hours) because the default became the phonons."""
    from ase.build import bulk
    from heatup.core import ledger
    from heatup.core.config import override
    from heatup.prepare.phases import write_phase
    p = write_phase(str(tmp_path), "Cu", "Fm-3m", bulk("Cu"))
    fp = ledger.fingerprint
    with override(**{"calc.backend": "emt"}):
        os.makedirs(os.path.join(p.path, "relaxation"), exist_ok=True)
        open(p.contcar, "w").write(open(p.poscar).read())
        monkeypatch.setattr(ledger, "fingerprint", lambda *a, **k: {x: y for x, y in fp(*a, **k).items() if x != "ti.reference"})
        ledger.record(p, "frenkel_ladd")
        monkeypatch.setattr(ledger, "fingerprint", fp)
        assert ledger.is_fresh(p, "frenkel_ladd")
        with override(**{"ti.T_ref": 200.0}):
            assert not ledger.is_fresh(p, "frenkel_ladd")


@pytest.mark.slow
def test_both_references_give_the_same_anchor(tmp_path):
    """Cu3Au-like cell with EMT: the anchors of the two references agree, and the phonons dissipate less."""
    import json
    from ase.build import bulk
    from heatup import run_plan
    from heatup.core.config import override
    from heatup.prepare.phases import write_phase
    from heatup.prepare.plan import prepare_phase
    out = {}
    for kind in ("einstein", "phonons"):
        with override(**{"calc.backend": "emt", "phases.database_root": str(tmp_path / kind), "ti.reference": kind,
                         "ti.supercell": (3, 3, 3), "ti.npt_steps": 4000, "ti.equil_steps": 4000, "ti.switch_steps": 2000,
                         "ti.switch_equil_steps": 500, "ti.spring_equil_steps": 1000, "ti.n_repeats": 2}):
            a = bulk("Cu", cubic=True)
            a.symbols[0] = "Au"
            p = write_phase(str(tmp_path / kind), "Cu3Au", "L12", a)
            prepare_phase(p, "target", steps=["relax", "frenkel_ladd"], operating_T=300.0, md_temperatures=[], gates=["relax"])
            run_plan([p], include_competing=False)
            out[kind] = json.load(open(tmp_path / kind / "Cu3Au" / "L12" / "ti" / "frenkel_ladd.json"))
    e, p = out["einstein"], out["phonons"]
    assert p["valid"] and p["reference"]["used"] == "phonons" and e["reference"]["used"] == "einstein"
    assert p["G_ref_eV_per_atom"] == pytest.approx(e["G_ref_eV_per_atom"], abs=1.5e-3)
    assert p["dissipation_meV_per_atom"] < 0.5 * e["dissipation_meV_per_atom"]


# ------------------------------------------------------------------------------------------------ the anchor's temperature and the path

def _phase(tmp_path, monkeypatch, runs, anchor=None):
    """A phase whose MD runs are only told: {T: species that diffuse}; *anchor*: contents of frenkel_ladd.json."""
    import json
    from heatup.core import ledger
    from heatup.core.layout import PhaseDir
    d = tmp_path / "db" / "LiX" / "P1"
    (d / "ti").mkdir(parents=True, exist_ok=True)
    if anchor is not None:
        (d / "ti" / "frenkel_ladd.json").write_text(json.dumps(anchor))
    monkeypatch.setattr(ledger, "md_temperatures", lambda p: sorted(runs))
    monkeypatch.setattr(ti, "_moving", lambda p, t: (runs[int(t)], runs[int(t)], ["Li", "X"]))
    return PhaseDir(str(d))


def test_anchor_temperature_from_the_md_runs(tmp_path, monkeypatch):
    f = lambda runs: ti.anchor_temperatures(_phase(tmp_path, monkeypatch, runs))
    assert f({}) == ([300.0, 200.0, 150.0, 100.0], {})
    assert f({300: [], 600: ["Li"]})[0][0] == 300.0                                     # diffusion only above
    t, why = f({300: ["Li"], 600: ["Li"]})
    assert t == [200.0, 150.0, 100.0] and list(why) == [300.0] and "Li already moves in md/300K" in why[300.0]
    assert f({250: [], 300: ["Li"]})[0] == [250.0, 200.0, 150.0, 100.0]                 # a colder run of its own
    assert f({80: ["Li"]})[0] == [100.0]                                                # nothing is safe: the lowest is tested
    with cfg.override(**{"ti.T_ref_lower": ()}):
        assert f({300: ["Li"]}) == ([300.0], {})                                        # as before: only what was asked
    p = _phase(tmp_path, monkeypatch, {}, {"valid": False, "T_ref_K": 300.0, "annealed": True})           # invalid anchor of an earlier version
    assert ti.untried_temperatures(p) == [200.0, 150.0, 100.0]
    p = _phase(tmp_path, monkeypatch, {}, {"valid": False, "T_ref_K": 100.0, "annealed": True, "tried": [{"T_K": t} for t in (300, 200, 150)]})
    assert ti.untried_temperatures(p) == []


def test_missing_md_runs_on_the_path(tmp_path, monkeypatch):
    """H = 3 kT + a step of 40 meV between 400 and 500 K."""
    H = lambda t: 3 * KB_EV * t + (0.04 if t > 450 else 0.0)
    nodes = [0.0, 150.0, 300.0, 400.0, 500.0, 600.0]
    p = _phase(tmp_path, monkeypatch, {300: [], 400: [], 500: ["Li"], 600: ["Li"]}, {"valid": True, "T_ref_K": 150.0})
    monkeypatch.setattr(ti, "enthalpy_points", lambda q: (np.array(nodes), np.array([H(t) for t in nodes]), []))
    e = ti.path_error(p, 600.0)
    assert [x[:2] for x in e] == [(150.0, 300.0), (300.0, 400.0), (400.0, 500.0), (500.0, 600.0)]
    assert e[2][2] == pytest.approx(0.5 * 0.04 * 600 * (1 / 400 - 1 / 500)) and sum(x[2] for x in e) == pytest.approx(e[2][2])
    assert ti.missing_temperatures(p, 600.0) == []                                      # 6 meV: close enough
    assert ti.missing_temperatures(p, 800.0) == [800.0]                                 # beyond the runs
    assert ti.missing_temperatures(p, 300.0) == [] and ti.path_error(p, 100.0)[0][:2] == (0.0, 150.0)
    nodes[:] = [0.0, 150.0, 300.0, 600.0]                                               # the step anywhere in 300 K
    assert ti.missing_temperatures(p, 600.0) == [450.0]
    monkeypatch.setattr("heatup.analyze.trajectory.run_transition", lambda *a, **k: {"per_species": {}, "cell_shape_strain": 0.0, "cell_volume_change": 0.0})
    p = _phase(tmp_path, monkeypatch, {300: [], 600: ["Li"]})
    assert ["too far apart" in x for x in ti.unreliable(p, 600.0)] == [True]
    nodes[:] = [0.0, 150.0, 300.0, 400.0, 500.0, 600.0]
    p = _phase(tmp_path, monkeypatch, {300: [], 400: [], 500: ["Li"], 600: ["Li"]})
    assert ti.unreliable(p, 600.0) == []                                                # diffusing ions are no reason
    p = _phase(tmp_path, monkeypatch, {300: [], 400: [], 500: ["Li"], 600: ["Li", "X"]})
    assert "molten" in ti.unreliable(p, 600.0)[0] and ti.unreliable(p, 500.0) == []
    monkeypatch.setattr("heatup.analyze.trajectory.run_transition", lambda q, t: {"per_species": {"X": {"rms_A": 1.2 if t > 550 else 0.1}, "Li": {"rms_A": 3.0 if t > 450 else 0.1}},
                                                                                 "cell_shape_strain": 0.0, "cell_volume_change": 0.0})
    p = _phase(tmp_path, monkeypatch, {300: [], 400: [], 500: ["Li"], 600: ["Li"]})
    assert "transformed at 600 K" in ti.unreliable(p, 600.0)[0] and ti.unreliable(p, 500.0) == []


class _Hopping(Calculator):
    """Framework X on springs; ions Li in a periodic potential (period 2 A, barrier 0.1 eV) fixed to the framework."""
    implemented_properties = ["energy", "forces"]

    def __init__(self, r0, li, m):
        super().__init__()
        self.r0, self.li, self.m = np.array(r0), np.array(li), np.array(m)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        d = self.atoms.positions - self.r0
        w = np.where(self.li, 0.0, self.m)[:, None] / self.m[~self.li].sum()
        s = d - (w * d).sum(0)                                     # relative to the framework's centre of mass
        q = np.pi
        g = np.where(self.li[:, None], 0.5 * 0.1 * q * np.sin(q * s), 5.0 * s)
        e = np.where(self.li[:, None], 0.5 * 0.1 * (1 - np.cos(q * s)), 2.5 * s ** 2).sum()
        self.results = {"energy": float(e), "forces": -g + w * g.sum(0)}


def test_one_flipping_atom_costs_kT_ln2():
    from heatup.compute.ti import hop_error
    d = np.zeros(104)
    assert hop_error(d, 100.0) == (0, 0.0)
    d[3], d[7] = 1.1, 0.6
    n, e = hop_error(d, 100.0)
    assert n == 2 and e == pytest.approx(2 * KB_EV * 100 * np.log(2) / 104) and 1e3 * e < 0.2          # 0.1 meV/atom: harmless
    assert hop_error(np.full(104, 2.0), 300.0)[1] > 0.01                                               # a superionic crystal: not


def test_anchor_with_a_flipping_atom_is_right():
    """One atom in a double well 0.8 A wide (barrier 0.02 eV) among 63 harmonic ones: the switched F agrees with the exact integral."""
    from ase import units
    from heatup.compute import ti as cti
    from heatup.analyze.ti import PhononReference  # noqa: F401 - the reference that is fitted

    n, T, k = 64, 100.0, 3.0
    rng = np.random.default_rng(5)
    a = Atoms(["Li"] * n, positions=np.stack(np.meshgrid(*[np.arange(4) * 3.0] * 3, indexing="ij"), -1).reshape(-1, 3), cell=[12.0] * 3, pbc=True)
    r0, h, B = a.positions.copy(), 0.4, 0.02

    class Wells(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            d = self.atoms.positions - r0
            c = d[1:].mean(0)                                                  # translation invariant: relative to the other atoms
            s = d - c
            g = k * s
            x = s[0, 0]
            e = 0.5 * k * (s[1:] ** 2).sum() + 0.5 * k * (s[0, 1:] ** 2).sum() + B * ((x / h) ** 2 - 1) ** 2
            g[0, 0] = 4 * B * x / h ** 2 * ((x / h) ** 2 - 1)
            f = -g
            f[1:] += g.sum(0) / (n - 1)
            self.results = {"energy": float(e), "forces": f}

    pot = Wells()
    a.calc = pot
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    MaxwellBoltzmannDistribution(a, temperature_K=T, rng=rng)
    with cfg.override(**{"md.timestep_fs": 2.0, "ti.equil_steps": 12000, "ti.switch_equil_steps": 2000, "ti.switch_steps": 12000, "ti.spring_equil_steps": 1000}):
        d = cti._reference(a, T, rng, lambda m: None, (1, 1, 1))
        w = [cti._cycle(a, pot, d["ref"], T, rng, lambda m: None, i, d["r0"]) for i in range(2)]
    F = d["ref"].free_energy(T) - np.mean([(x["W_forward_eV"] - x["W_backward_eV"]) / 2 for x in w])
    # exact: the same crystal with a harmonic atom 0, whose F is that of the matrix of second derivatives, times the ratio of the integrals over x
    H = np.eye(3 * n) * k
    P = np.zeros((3 * n, 3 * n))
    for i in range(3):
        col = np.zeros(3 * n)
        col[3 + i::3] = 1.0 / (n - 1)
        P[i::3] = np.repeat(col[None], n, 0)
    J = np.eye(3 * n) - P
    m = a.get_masses()[0]
    om2 = np.sort(np.linalg.eigvalsh(J.T @ H @ J / m))[3:]
    hw = units._hbar * np.sqrt(om2 * units._e / units._amu * 1e20) / units._e
    x = np.linspace(-2, 2, 20001)
    kT = KB_EV * T
    ratio = np.trapezoid(np.exp(-B * ((x / h) ** 2 - 1) ** 2 / kT), x) / np.trapezoid(np.exp(-0.5 * k * x ** 2 / kT), x)
    exact = kT * np.log(hw / kT).sum() - kT * np.log(ratio)
    assert (F - exact) / n == pytest.approx(0.0, abs=3e-4)                                             # eV/atom


def _ramp_nvt(atoms, T1, T2, steps, P_GPa, rng):
    from heatup.compute import ti as cti
    for k in range(4):
        dyn = cti._dyn(atoms, T1 + (T2 - T1) * (k + 0.5) / 4, rng)
        for _ in range(steps // 4):
            dyn.step()


def test_anchor_goes_down_until_nothing_hops(tmp_path, monkeypatch):
    """Ions that hop at 300 K: found in the NVT run, nothing switched there, valid anchor further down."""
    import json
    from ase.build import bulk
    from heatup.compute import ti as cti
    from heatup.core import ledger
    from heatup.prepare.phases import write_phase
    unit = bulk("LiCl", "rocksalt", a=4.0, cubic=True)
    p = write_phase(str(tmp_path / "db"), "LiCl", "Fm-3m", unit)
    os.makedirs(os.path.join(p.path, "relaxation"), exist_ok=True)
    open(p.contcar, "w").write(open(p.poscar).read())
    open(os.path.join(p.path, "relaxation", "energy.json"), "w").write(json.dumps({"energy_eV": 0.0, "enthalpy_eV_per_atom": 0.0, "converged": True}))
    made = {}

    def potential(device, material=None, **k):
        a, _ = cti.build_ti_cell(p)
        made["n"] = len(a)
        return _Hopping(a.positions, a.numbers == 3, a.get_masses())

    monkeypatch.setattr(cti, "build_calculator", potential)
    monkeypatch.setattr(cti, "release_calculator", lambda c: None)
    monkeypatch.setattr(cti, "_npt", lambda a, *x: {"V_mean_A3": a.get_volume(), "V_std_A3": 0.0, "Epot_mean_eV": 0.0, "V_drift_rel": 0.0, "cell": a.cell.array.copy()})
    monkeypatch.setattr(type(p), "has_relaxation", lambda self: True)
    monkeypatch.setattr(cti, "_ramp", _ramp_nvt)
    with cfg.override(**{"calc.backend": "emt", "ti.supercell": (2, 2, 2), "md.timestep_fs": 1.0, "ti.equil_steps": 6000, "ti.switch_equil_steps": 1000,
                         "ti.switch_steps": 3000, "ti.spring_equil_steps": 500}):
        cti.run_frenkel_ladd(p)
        f = json.load(open(os.path.join(p.ti_dir, "frenkel_ladd.json")))
        assert f["valid"] and f["T_ref_K"] < 300 and f["T_ref_requested_K"] == 300 and f["tried"][0]["T_K"] == 300 and "moved up to" in f["tried"][0]["reason"]
        assert any("instead of 300 K" in x for x in f["flags"])
        text = open(os.path.join(p.ti_dir, "ti.log")).read()
        assert "moved" in text and "repeat 1" not in text[:text.index("moved")]                                                  # nothing switched at 300 K
        assert f["hop_error_eV_per_atom"] <= 1e-3 and abs(f["dissipation_meV_per_atom"]) <= 1.0
        assert ledger.is_fresh(p, "frenkel_ladd")
    with cfg.override(**{"calc.backend": "emt", "ti.supercell": (2, 2, 2), "md.timestep_fs": 1.0, "ti.equil_steps": 6000, "ti.T_ref_lower": ()}):
        cti.run_frenkel_ladd(p, force=True)
        f = json.load(open(os.path.join(p.ti_dir, "frenkel_ladd.json")))
        assert not f["valid"] and "moved up to" in f["invalid_reasons"][0]
        assert ledger.is_fresh(p, "frenkel_ladd")                                       # nothing left to try with these settings
        with cfg.override(**{"ti.T_ref_lower": (150.0,)}):
            assert not ledger.is_fresh(p, "frenkel_ladd")


def test_ions_relaxed_onto_a_saddle_are_annealed_first(tmp_path, monkeypatch):
    """Li left 1 A from its minimum by a relaxation with fixed symmetry, and moving in the MD at 300 K: heated, cooled, then anchored."""
    import json
    from ase.build import bulk
    from heatup.compute import ti as cti
    from heatup.core import ledger
    from heatup.prepare.phases import write_phase
    p = write_phase(str(tmp_path / "db"), "LiCl", "Fm-3m", bulk("LiCl", "rocksalt", a=4.0, cubic=True))
    os.makedirs(os.path.join(p.path, "relaxation"), exist_ok=True)
    open(p.contcar, "w").write(open(p.poscar).read())
    open(os.path.join(p.path, "relaxation", "energy.json"), "w").write(json.dumps({"energy_eV": 0.0, "enthalpy_eV_per_atom": 0.6, "converged": True}))

    def potential(device, material=None, **k):
        a, _ = cti.build_ti_cell(p)
        li = a.numbers == 3
        return _Hopping(a.positions + np.where(li, 1.0, 0.0)[:, None], li, a.get_masses())           # the start is the top of all three barriers

    monkeypatch.setattr(cti, "build_calculator", potential)
    monkeypatch.setattr(cti, "release_calculator", lambda c: None)
    monkeypatch.setattr(cti, "_ramp", _ramp_nvt)
    monkeypatch.setattr(cti, "_npt", lambda a, *x: {"V_mean_A3": a.get_volume(), "V_std_A3": 0.0, "Epot_mean_eV": 0.0, "V_drift_rel": 0.0, "cell": a.cell.array.copy()})
    monkeypatch.setattr(type(p), "has_relaxation", lambda self: True)
    monkeypatch.setattr(ledger, "md_temperatures", lambda q: [300])
    monkeypatch.setattr(ti, "_moving", lambda q, t: (["Li"], ["Li"], ["Li", "Cl"]))
    with cfg.override(**{"calc.backend": "emt", "ti.supercell": (2, 2, 2), "md.timestep_fs": 1.0, "ti.equil_steps": 4000, "ti.switch_equil_steps": 1000,
                         "ti.switch_steps": 3000, "ti.spring_equil_steps": 500, "ti.anneal_steps": 6000}):
        cti.run_frenkel_ladd(p)
        f = json.load(open(os.path.join(p.ti_dir, "frenkel_ladd.json")))
        assert f["valid"] and f["annealed"] and f["T_ref_K"] < 300 and f["reference"]["used"] == "phonons", f.get("tried")
        assert f["minimum_below_relaxed_eV_per_atom"] == pytest.approx(-0.15, abs=0.01)                 # half of the atoms, 3 x 0.1 eV
        assert any("is no minimum: 150 meV/atom" in x or "is no minimum: 1" in x for x in f["flags"]) and f["H_from"] == "npt"
        monkeypatch.setattr(ledger, "md_temperatures", lambda q: [])
        assert ti.enthalpy_points(p)[1][0] == pytest.approx(0.45, abs=0.01)                             # the 0 K point is that of the minimum
        monkeypatch.setattr(ledger, "md_temperatures", lambda q: [300])
        json.dump({"valid": False, "T_ref_K": 100.0, "tried": [{"T_K": t} for t in (300, 200, 150, 100)]}, open(os.path.join(p.ti_dir, "frenkel_ladd.json"), "w"))
        assert ti.untried_temperatures(p) == [200.0, 150.0, 100.0]                                      # never annealed: worth another try


def test_anchor_takes_the_cell_of_the_md_run(tmp_path):
    """EMT Cu: with md/300K on disk no NPT of its own, and the same G within the noise."""
    import json
    from ase.build import bulk
    from heatup.compute.runtime import run_step
    from heatup.prepare.phases import write_phase
    from heatup.prepare.export import build_md_cell
    p = write_phase(str(tmp_path / "db"), "Cu", "Fm-3m", bulk("Cu"))
    with cfg.override(**{"calc.backend": "emt", "phases.database_root": str(tmp_path / "db"), "run.in_process": ["relax", "md", "frenkel_ladd"], "md.supercell": (5, 5, 5), "md.timestep_fs": 2.0,
                         "md.n_steps": 3000, "md.nblock": 5, "analysis.equil_ps": 2.0, "ti.supercell": (3, 3, 3), "ti.npt_steps": 4000, "ti.equil_steps": 2000,
                         "ti.switch_equil_steps": 500, "ti.switch_steps": 2000, "ti.spring_equil_steps": 500}):
        assert run_step("relax", p)
        build_md_cell(p)
        assert run_step("md", p, temperature=300)
        r = {}
        for reuse in (True, False):
            with cfg.override(**{"ti.reuse_md": reuse}):
                assert run_step("frenkel_ladd", p, force=True)
            r[reuse] = json.load(open(os.path.join(p.ti_dir, "frenkel_ladd.json")))
    a, b = r[True], r[False]
    assert a["H_from"] == "md/300K" and a["H_n_atoms"] == 125 and a["n_atoms"] == 27 and a["steps"]["npt"] == 0 and b["H_from"] == "npt"
    assert a["V_A3_per_atom"] == pytest.approx(b["V_A3_per_atom"], rel=5e-3)
    assert a["G_ref_eV_per_atom"] == pytest.approx(b["G_ref_eV_per_atom"], abs=2e-3)
