"""heatup.compute.ti
====================
Step ``frenkel_ladd``: the absolute Gibbs energy of a phase at ONE temperature ``ti.T_ref`` (the anchor of the
vibrational models ``TI`` / ``TI_quantum``; method and conventions in :mod:`heatup.analyze.ti`).

Layout::

    ti/POSCAR                 supercell (sizing: ti.supercell / ti.min_cell_A / ti.max_atoms, same rule as md)
    ti/frenkel_ladd.json      G(T_ref), H(T_ref), V, reference, work, dissipation, checks (``valid`` + reasons, flags)
    ti/switching.npz          lambda and U_E - U along every switch (every ``ti.record_stride`` steps)
    ti/ti.log                 progress
    ti/step_frenkel_ladd.json

Protocol (all Langevin BAOAB, Leimkuhler & Matthews 2013: accurate configurational averages, which is what TI needs;
stochastic so the near-harmonic end is ergodic):

1. NPT at T_ref and ``md.pressure_GPa`` (``ti.npt_steps``; variable cell, shape kept if ``ti.hydrostatic``) -> mean cell,
   <E_pot>, <V>  (H(T_ref) node).
2. NVT at the mean cell (``ti.equil_steps``) -> mean positions r0 and the harmonic reference U_E (``ti.reference``): the
   phonons of this run (force constants fitted to its forces) or an Einstein crystal (k = 3 kT / <|u|^2> per species).
   Checks: no atom may move away from its site (``ti.max_drift_A``; else the anchor is INVALID: diffusion or a
   transformation at T_ref -> choose a lower ``ti.T_ref`` or anchor a neighbouring phase), space group of the
   time-averaged structure vs the relaxed one (flag).
3. ``ti.n_repeats`` x [equilibrate on U, switch U -> U_E, equilibrate on U_E (no potential calls),
   switch U_E -> U] with lambda(t) of ``analyze.ti.switching_lambda`` over ``ti.switch_steps`` each.
"""
from __future__ import annotations

import logging
import os
import time

import numpy as np
from ase import units
from ase.calculators.calculator import Calculator, all_changes
try:
    from ase.md.langevinbaoab import LangevinBAOAB
except ImportError as _exc:                       # pragma: no cover
    raise ImportError("step frenkel_ladd needs ase.md.langevinbaoab (a recent ASE; tested with 3.29): "
                      "pip install -U ase") from _exc
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from heatup.analyze import ti as ati
from heatup.compute.calculator import build_calculator, calculator_label, release_calculator
from heatup.core import ledger, provenance
from heatup.core.config import KB_EV, GPA_TO_EV_A3, cfg
from heatup.core.layout import PhaseDir, read_structure, spacegroup, upper_triangular, write_json, write_poscar

log = logging.getLogger("heatup")


class SwitchCalculator(Calculator):
    """(1 - lambda) U + lambda U_E.  The potential is evaluated only while needed (``need_potential``); its own result
    cache makes a change of lambda at fixed positions free.  ``u_potential`` / ``u_springs``: last energies (eV)."""
    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, potential, ref: "ati.EinsteinReference | ati.PhononReference"):
        super().__init__()
        self.potential, self.ref = potential, ref
        self.lam = 0.0
        self.need_potential = True
        self.u_potential = self.u_springs = float("nan")

    def set_lambda(self, lam: float) -> None:
        self.lam = float(lam)
        self.results = {}

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        e_s, f_s = self.ref.energy_forces(self.atoms.positions)
        self.u_springs = e_s
        lam = self.lam
        if self.need_potential or lam < 1.0:
            e_p = float(self.potential.get_potential_energy(self.atoms))
            f_p = np.asarray(self.potential.get_forces(self.atoms))
            self.u_potential = e_p
            e = (1.0 - lam) * e_p + lam * e_s
            f = (1.0 - lam) * f_p + lam * f_s
        else:
            self.u_potential = float("nan")
            e, f = e_s, f_s
        self.results = {"energy": e, "free_energy": e, "forces": f}


def build_ti_cell(phase: PhaseDir):
    from heatup.prepare.export import _md_repetitions
    unit = upper_triangular(read_structure(phase.contcar))
    reps = _md_repetitions(unit, cfg.ti)
    sc = unit.repeat(reps)
    os.makedirs(phase.ti_dir, exist_ok=True)
    write_poscar(os.path.join(phase.ti_dir, "POSCAR"), sc)
    return sc, list(reps)


def _dyn(atoms, T, rng, stress=None):
    c = cfg.ti
    dt = (c.timestep_fs or cfg.md.timestep_fs) * units.fs
    kw = dict(temperature_K=T, T_tau=c.T_tau_fs * units.fs, rng=rng)
    if stress is not None:
        kw.update(externalstress=stress, hydrostatic=c.hydrostatic, P_tau=20.0 * c.T_tau_fs * units.fs)
    return LangevinBAOAB(atoms, dt, **kw)


class _Log:
    def __init__(self, path):
        self.fh = open(path, "a")
        self.t0 = time.time()

    def __call__(self, msg):
        self.fh.write(f"[{time.time() - self.t0:8.0f} s] {msg}\n")
        self.fh.flush()
        log.info(msg)

    def close(self):
        self.fh.close()


def _npt(atoms, T, P_eV, rng, say) -> dict:
    n = cfg.ti.npt_steps
    dyn = _dyn(atoms, T, rng, stress=-P_eV)
    cells, ep, vol = [], [], []
    for i in range(n):
        dyn.step()
        if i >= n // 2 and i % 10 == 0:
            cells.append(atoms.cell.array.copy())
            ep.append(atoms.get_potential_energy())
            vol.append(atoms.get_volume())
        if (i + 1) % max(1, n // 10) == 0:
            say(f"  NPT {i + 1}/{n}: V = {atoms.get_volume():.2f} A3, E_pot = {atoms.get_potential_energy():.4f} eV")
    vol = np.array(vol)
    q = max(1, len(vol) // 4)
    mean_cell = np.mean(cells, axis=0)
    atoms.set_cell(mean_cell, scale_atoms=True)
    return {"V_mean_A3": float(vol.mean()), "V_std_A3": float(vol.std()), "Epot_mean_eV": float(np.mean(ep)),
            "V_drift_rel": float((vol[-q:].mean() - vol[:q].mean()) / vol.mean()), "cell": mean_cell}


def _reference(atoms, T, rng, say, reps=(1, 1, 1)) -> dict:
    c = cfg.ti
    n = c.equil_steps
    dyn = _dyn(atoms, T, rng)
    m = atoms.get_masses()
    samples, forces, epot = [], [], []
    for i in range(n):
        dyn.step()
        if i >= n // 2 and i % max(1, c.sample_stride) == 0:
            p = atoms.positions
            samples.append(p - (m[:, None] * p).sum(0) / m.sum())
            forces.append(atoms.get_forces())                  # of the step just made (cached: no extra potential call)
            epot.append(atoms.get_potential_energy())
    S = np.array(samples)                                      # (ns, N, 3), centre of mass removed, unwrapped
    r0 = S.mean(0)
    msd_atom = ((S - r0) ** 2).sum(-1).mean(0)                 # A^2
    q = max(1, len(S) // 4)
    drift = np.linalg.norm(S[-q:].mean(0) - S[:q].mean(0), axis=1)
    sym = np.array(atoms.get_chemical_symbols())
    msd_sp = {s: float(msd_atom[sym == s].mean()) for s in sorted(set(sym))}
    k_sp = {s: 3.0 * KB_EV * T / v for s, v in msd_sp.items()}
    ref, info = ati.choose_reference(S, forces, epot, m, sym, reps, T, c.reference)
    com = (m[:, None] * atoms.positions).sum(0) / m.sum()
    ref.r0 = ref.r0 + com
    say(f"  reference: {info['used']}; sd(U - U_E) on unseen frames, kT: Einstein {info['sd_einstein_kT']:.1f}, phonons "
        + ("-" if info["sd_phonons_kT"] is None else f"{info['sd_phonons_kT']:.1f}")
        + (f" ({info['note']})" if info["note"] else ""))
    say(f"  reference: msd {', '.join(f'{s} {v:.4f}' for s, v in msd_sp.items())} A2; "
        f"max site drift {drift.max():.3f} A")
    return {"ref": ref, "info": info, "r0": r0 + com, "msd_A2": msd_sp,
            "k_eV_A2": k_sp, "max_drift_A": float(drift.max())}


def _switch(dyn, sw, n, forward: bool, stride: int) -> tuple[float, np.ndarray, np.ndarray]:
    lam_all, du_all = np.empty(n + 1), np.empty(n + 1)
    for i in range(n + 1):
        tau = i / n
        sw.set_lambda(float(ati.switching_lambda(tau if forward else 1.0 - tau)))
        dyn._update_accel()                                     # forces of the new lambda (potential cached)
        lam_all[i] = sw.lam
        du_all[i] = sw.u_springs - sw.u_potential
        if i < n:
            dyn.step()
    work = float(np.trapezoid(du_all, lam_all))
    return work, lam_all[::stride], du_all[::stride]


def _cycle(atoms, potential, ref, T, rng, say, i) -> dict:
    c = cfg.ti
    sw = SwitchCalculator(potential, ref)
    atoms.calc = sw
    sw.set_lambda(0.0)
    dyn = _dyn(atoms, T, rng)
    for _ in range(c.switch_equil_steps):
        dyn.step()
    wf, lf, df = _switch(dyn, sw, c.switch_steps, True, c.record_stride)
    sw.need_potential = False
    sw.set_lambda(1.0)
    dyn._update_accel()
    for _ in range(c.spring_equil_steps):
        dyn.step()
    sw.need_potential = True
    wb, lb, db = _switch(dyn, sw, c.switch_steps, False, c.record_stride)
    n = len(atoms)
    say(f"  repeat {i + 1}: W_fwd = {1e3 * wf / n:.3f}, W_bwd = {1e3 * wb / n:.3f}, "
        f"dissipation = {1e3 * 0.5 * (wf + wb) / n:.3f} meV/atom")
    atoms.calc = potential
    return {"W_forward_eV": wf, "W_backward_eV": wb, "lam_f": lf, "du_f": df, "lam_b": lb, "du_b": db}


def run_frenkel_ladd(phase_dir, device: str = "cpu", force: bool = False) -> None:
    phase = PhaseDir.of(phase_dir)
    c = cfg.ti
    out = os.path.join(phase.ti_dir, "frenkel_ladd.json")
    if not force and os.path.exists(out) and ledger.is_fresh(phase, "frenkel_ladd"):
        log.info("[cached] %s/ti (up to date, not recomputed)", phase.tag)
        return
    if not phase.has_relaxation():
        raise FileNotFoundError(f"{phase.tag}: converged relaxation required first")
    T = float(c.T_ref)
    P_GPa = float(cfg.md.pressure_GPa)
    atoms, reps = build_ti_cell(phase)
    n = len(atoms)
    say = _Log(os.path.join(phase.ti_dir, "ti.log"))
    say(f"Frenkel-Ladd {phase.tag}: {n} atoms (reps {reps}), T_ref = {T:g} K, P = {P_GPa:g} GPa, "
        f"{calculator_label(phase.material)}")
    rng = np.random.default_rng(c.seed)
    potential = build_calculator(device, material=phase.material)
    t0 = time.time()
    try:
        atoms.calc = potential
        MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=rng)
        Stationary(atoms)
        npt = _npt(atoms, T, P_GPa * GPA_TO_EV_A3, rng, say)
        ref_d = _reference(atoms, T, rng, say, reps)
        ref = ref_d["ref"]
        cycles = [_cycle(atoms, potential, ref, T, rng, say, i) for i in range(max(1, c.n_repeats))]
    finally:
        atoms.calc = None
        release_calculator(potential)
        say.close()

    est = ati.frenkel_ladd_estimate([x["W_forward_eV"] for x in cycles], [x["W_backward_eV"] for x in cycles])
    F_E = ref.free_energy(T)
    V = float(np.abs(np.linalg.det(npt["cell"])))
    P = P_GPa * GPA_TO_EV_A3
    F = F_E - est["dF_eV"]
    G = (F + P * V) / n
    H_ref = (npt["Epot_mean_eV"] + 0.5 * (3 * n - 3) * KB_EV * T + P * npt["V_mean_A3"]) / n

    invalid, flags = [], []
    if ref_d["max_drift_A"] > c.max_drift_A:
        invalid.append(f"an atom moved {ref_d['max_drift_A']:.2f} A from its site at T_ref = {T:g} K (> ti.max_drift_A "
                       f"= {c.max_drift_A:g}): diffusion or transformation - lower ti.T_ref or anchor another phase")
    try:
        sg_relaxed = spacegroup(read_structure(phase.contcar), 1e-3)
        avg = atoms.copy()
        avg.positions = ref_d["r0"]
        avg.wrap()
        sg_avg = spacegroup(avg, c.symprec_avg)
        if sg_avg[0] != sg_relaxed[0]:
            flags.append(f"TI anchor: time-averaged structure at {T:g} K has space group {sg_avg[1]} ({sg_avg[0]}), "
                         f"relaxed {sg_relaxed[1]} ({sg_relaxed[0]}): check that the phase is the one intended")
    except Exception as exc:  # noqa: BLE001
        sg_relaxed = sg_avg = None
        flags.append(f"TI anchor: symmetry check failed ({exc})")
    diss = 1e3 * est["dissipation_eV"] / n
    if abs(diss) > c.max_dissipation_meV:
        flags.append(f"TI anchor: dissipation {diss:.2f} meV/atom > {c.max_dissipation_meV:g}: increase ti.switch_steps")
    if est["dF_std_eV"] is not None and 1e3 * est["dF_std_eV"] / n > c.max_dissipation_meV:
        flags.append(f"TI anchor: spread between repeats {1e3 * est['dF_std_eV'] / n:.2f} meV/atom")
    if c.reference == "phonons" and ref.kind != "phonons":
        flags.append(f"TI anchor: Einstein crystal used instead of the phonons ({ref_d['info']['note']})")
    if abs(npt["V_drift_rel"]) > 0.01:
        flags.append(f"TI anchor: volume drifts by {100 * npt['V_drift_rel']:.1f}% during NPT: increase ti.npt_steps")
    if abs(P_GPa - cfg.relax.pressure_GPa) > 1e-9:
        flags.append(f"TI anchor: md.pressure_GPa = {P_GPa:g} differs from relax.pressure_GPa = {cfg.relax.pressure_GPa:g}")

    np.savez_compressed(os.path.join(phase.ti_dir, "switching.npz"),
                        **{f"{k}_{i}": x[k] for i, x in enumerate(cycles) for k in ("lam_f", "du_f", "lam_b", "du_b")})
    write_json(out, {
        "valid": not invalid, "invalid_reasons": invalid, "flags": flags,
        "T_ref_K": T, "pressure_GPa": P_GPa, "n_atoms": n, "supercell": reps,
        "G_ref_eV_per_atom": G, "F_ref_eV_per_atom": F / n, "H_ref_eV_per_atom": H_ref,
        "reference": ref_d["info"], "F_reference_eV_per_atom": F_E / n, "dF_eV_per_atom": est["dF_eV"] / n,
        "dF_std_eV_per_atom": None if est["dF_std_eV"] is None else est["dF_std_eV"] / n,
        "dissipation_meV_per_atom": diss, "n_repeats": est["n_repeats"],
        "work": [{"forward_eV": x["W_forward_eV"], "backward_eV": x["W_backward_eV"]} for x in cycles],
        "V_A3_per_atom": V / n, "V_std_A3_per_atom": npt["V_std_A3"] / n, "V_drift_rel": npt["V_drift_rel"],
        "cell": npt["cell"].tolist(), "Epot_mean_eV_per_atom": npt["Epot_mean_eV"] / n,
        "springs_eV_A2": ref_d["k_eV_A2"], "msd_A2": ref_d["msd_A2"], "max_site_drift_A": ref_d["max_drift_A"],
        "spacegroup_relaxed": sg_relaxed, "spacegroup_average": sg_avg,
        "steps": {"npt": c.npt_steps, "equil": c.equil_steps, "switch_equil": c.switch_equil_steps,
                  "switch": c.switch_steps, "spring_equil": c.spring_equil_steps},
        "timestep_fs": c.timestep_fs or cfg.md.timestep_fs, "T_tau_fs": c.T_tau_fs, "wall_s": time.time() - t0,
        "calculator": calculator_label(phase.material), "seed": c.seed,
        "meta": provenance.stamp("thermodynamic_integration"),
    })
    ledger.record(phase, "frenkel_ladd")
    log.info("%s: G(%g K) = %.5f eV/atom (dissipation %.3f meV/atom)%s", phase.tag, T, G, diss,
             "" if not invalid else "  INVALID: " + "; ".join(invalid))
