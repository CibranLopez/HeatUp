"""Thermodynamic integration (heatup.analyze.ti / heatup.compute.ti): analytic checks, no MLIP."""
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


def test_choose_reference():
    Phi, m, reps = _lattice()
    T, rng = 400.0, np.random.default_rng(3)
    sym = np.tile(["Mg", "Ni"], len(m) // 2)
    u, f, e, _ = _canonical(Phi, m, T, 80, rng)
    ref, info = ti.choose_reference(u, f, e, m, sym, reps, T)
    assert ref.kind == info["used"] == "phonons" and info["sd_phonons_kT"] < 0.2 * info["sd_einstein_kT"]
    ref, info = ti.choose_reference(u, f, e, m, sym, reps, T, "einstein")
    assert ref.kind == "einstein" and info["sd_phonons_kT"] is None
    ref, info = ti.choose_reference(u, rng.normal(size=f.shape) * 20, e, m, sym, reps, T)            # useless forces
    assert ref.kind == "einstein" and "not closer" in info["note"]
    ref, info = ti.choose_reference(u[:16], f[:16], e[:16], m, sym, reps, T, "phonons")              # too few frames
    assert ref.kind == "einstein" and "frames" in info["note"]
    with pytest.raises(ValueError):
        ti.choose_reference(u, f, e, m, sym, reps, T, "debye")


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
