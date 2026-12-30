"""heatup.compute.ti
====================
Step ``frenkel_ladd``: the absolute Gibbs energy of a phase at ONE temperature T_ref (the anchor of the vibrational models ``TI`` / ``TI_quantum``; method and conventions in :mod:`heatup.analyze.ti`).

Layout::

    ti/POSCAR                 supercell (sizing: ti.supercell / ti.min_cell_A / ti.max_atoms, same rule as md)
    ti/frenkel_ladd.json      G(T_ref), H(T_ref), V, reference, work, dissipation, checks (``valid`` + reasons, flags)
    ti/switching.npz          lambda and U_E - U along every switch (every ``ti.record_stride`` steps)
    ti/ti.log                 progress
    ti/step_frenkel_ladd.json

Protocol (all Langevin BAOAB, Leimkuhler & Matthews 2013: accurate configurational averages, which is what TI needs;
stochastic so the near-harmonic end is ergodic):

0. T_ref: the highest of ``ti.T_ref``, ``ti.T_ref_lower`` and the colder MD runs of the phase at which no MD run shows diffusion
   (``analyze.ti.anchor_temperatures``).  If an atom leaves its site in step 2 or 3, the next lower one is tried; ``tried`` in the
   result says which and why.  Where ions move, the start is not the relaxed structure but the same crystal heated to where they move
   and cooled slowly (``ti.anneal_steps``, :func:`_anneal`): relaxed with fixed symmetry they may sit on no minimum at all.
1. Mean cell, <E_pot>, <V>: from the finished NPT run ``md/<T_ref>K`` (``ti.reuse_md``), else
   NPT at T_ref and ``md.pressure_GPa`` (``ti.npt_steps``; variable cell, shape kept if ``ti.hydrostatic``) -> mean cell,
   <E_pot>, <V>  (H(T_ref) node).
2. NVT at the mean cell (``ti.equil_steps``) -> mean positions r0 and the harmonic reference U_E (``ti.reference``): the
   phonons of this run (force constants fitted to its forces; default) or an Einstein crystal (k = 3 kT / <|u|^2> per species).
   Checks: no atom may move away from its site (``ti.max_drift_A``; else nothing is switched and a lower temperature is tried;
   INVALID if none is left: anchor a neighbouring phase), space group of the time-averaged structure vs the relaxed one (flag).
3. ``ti.n_repeats`` x [equilibrate on U, switch U -> U_E, equilibrate on U_E (no potential calls),
   switch U_E -> U] with lambda(t) of ``analyze.ti.switching_lambda`` over ``ti.switch_steps`` each.
   The sites are checked again before the first and after the second switch, where the potential alone holds the atoms.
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
    skip, prod, stride = c.equil_steps // 2, c.equil_steps - c.equil_steps // 2, max(1, c.sample_stride)
    if c.reference != "einstein":                              # enough frames for the phonons of a large relaxed cell
        prod, stride = ati.sampling(prod, stride, len(atoms) // int(np.prod(reps)))
    n = skip + prod
    dyn = _dyn(atoms, T, rng)
    m = atoms.get_masses()
    samples, forces, epot = [], [], []
    for i in range(n):
        dyn.step()
        if i >= skip and (i - skip) % stride == 0:
            p = atoms.positions
            samples.append(p - (m[:, None] * p).sum(0) / m.sum())
            forces.append(atoms.get_forces())                  # of the step just made (cached: no extra potential call)
            epot.append(atoms.get_potential_energy())
    S = np.array(samples)                                      # (ns, N, 3), centre of mass removed, unwrapped
    r0 = S.mean(0)
    msd_atom = ((S - r0) ** 2).sum(-1).mean(0)                 # A^2
    q = max(1, len(S) // 4)
    quarters = [S[i * q:(i + 1) * q].mean(0) for i in range(3)] + [S[-q:].mean(0)]
    drift = np.max([np.linalg.norm(a - b, axis=1) for i, a in enumerate(quarters) for b in quarters[:i]], axis=0)
    sym = np.array(atoms.get_chemical_symbols())
    msd_sp = {s: float(msd_atom[sym == s].mean()) for s in sorted(set(sym))}
    k_sp = {s: 3.0 * KB_EV * T / v for s, v in msd_sp.items()}
    movers, err = hop_error(drift, T)
    if movers:
        say(f"  {movers} atom(s) moved up to {drift.max():.2f} A at {T:g} K: up to {1e3 * err:.2f} meV/atom")
    if err > c.max_hop_error_eV:
        return {"max_drift_A": float(drift.max()), "msd_A2": msd_sp, "movers": movers}
    ref, info = ati.choose_reference(S, forces, epot, m, sym, reps, T, c.reference)
    com = (m[:, None] * atoms.positions).sum(0) / m.sum()
    ref.r0 = ref.r0 + com
    say(f"  reference: {info['used']}; sd(U - U_E) on unseen frames, kT: Einstein {info['sd_einstein_kT']:.1f}, phonons "
        + ("-" if info["sd_phonons_kT"] is None else f"{info['sd_phonons_kT']:.1f}")
        + (f" ({info['note']})" if info["note"] else ""))
    say(f"  reference: msd {', '.join(f'{s} {v:.4f}' for s, v in msd_sp.items())} A2; "
        f"max site drift {drift.max():.3f} A")
    return {"ref": ref, "info": info, "r0": r0 + com, "msd_A2": msd_sp,
            "k_eV_A2": k_sp, "max_drift_A": float(drift.max()), "movers": movers}


def _site_shift(mean_pos, r0, m) -> np.ndarray:
    """Distance (A) of every mean position from its site, both relative to the centre of mass."""
    d = np.asarray(mean_pos) - r0
    return np.linalg.norm(d - (m[:, None] * d).sum(0) / m.sum(), axis=1)


def hop_error(moved_A, T: float) -> tuple[int, float]:
    """``(number of atoms that moved more than ti.max_drift_A, what the anchor can miss because of them in eV/atom)``.  An atom that flips
    between two positions has up to k ln 2 of entropy that a run may have sampled badly: kT ln 2 each, spread over the cell."""
    n = int((np.asarray(moved_A) > cfg.ti.max_drift_A).sum())
    return n, n * KB_EV * T * np.log(2.0) / len(moved_A)


def _switch(dyn, sw, n, forward: bool, stride: int, tail: list | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """*tail*: receives the mean positions of the last fifth (lambda < 0.02 at the end of a backward switch)."""
    lam_all, du_all = np.empty(n + 1), np.empty(n + 1)
    acc, na = 0.0, 0
    for i in range(n + 1):
        tau = i / n
        sw.set_lambda(float(ati.switching_lambda(tau if forward else 1.0 - tau)))
        dyn._update_accel()                                     # forces of the new lambda (potential cached)
        lam_all[i] = sw.lam
        du_all[i] = sw.u_springs - sw.u_potential
        if tail is not None and i >= 0.8 * n:
            acc, na = acc + dyn.atoms.positions, na + 1
        if i < n:
            dyn.step()
    if tail is not None:
        tail.append(acc / na)
    work = float(np.trapezoid(du_all, lam_all))
    return work, lam_all[::stride], du_all[::stride]


def _cycle(atoms, potential, ref, T, rng, say, i, r0=None) -> dict:
    """One forward and one backward switch.  *r0*: the sites; ``shift_A`` says how far every atom was from its own where the potential
    alone holds it, before and after (``None`` without *r0*); if too many are too far before, nothing is switched."""
    c = cfg.ti
    sw = SwitchCalculator(potential, ref)
    atoms.calc = sw
    sw.set_lambda(0.0)
    dyn = _dyn(atoms, T, rng)
    m, shift, acc, half = atoms.get_masses(), None, 0.0, c.switch_equil_steps // 2
    for j in range(c.switch_equil_steps):
        dyn.step()
        if j >= half:
            acc = acc + atoms.positions
    if r0 is not None and c.switch_equil_steps:
        shift = _site_shift(acc / (c.switch_equil_steps - half), r0, m)
        if hop_error(shift, T)[1] > c.max_hop_error_eV:
            atoms.calc = potential
            return {"shift_A": shift}
    wf, lf, df = _switch(dyn, sw, c.switch_steps, True, c.record_stride)
    sw.need_potential = False
    sw.set_lambda(1.0)
    dyn._update_accel()
    for _ in range(c.spring_equil_steps):
        dyn.step()
    sw.need_potential = True
    tail: list = []
    wb, lb, db = _switch(dyn, sw, c.switch_steps, False, c.record_stride, tail)
    if r0 is not None:
        last = _site_shift(tail[0], r0, m)
        shift = last if shift is None else np.maximum(shift, last)
    n = len(atoms)
    say(f"  repeat {i + 1}: W_fwd = {1e3 * wf / n:.3f}, W_bwd = {1e3 * wb / n:.3f}, "
        f"dissipation = {1e3 * 0.5 * (wf + wb) / n:.3f} meV/atom")
    atoms.calc = potential
    return {"shift_A": shift, "W_forward_eV": wf, "W_backward_eV": wb, "lam_f": lf, "du_f": df, "lam_b": lb, "du_b": db}


def _cell_from_md(phase: PhaseDir, T: float, reps, P_GPa: float, relaxed_cell) -> tuple[dict | None, str]:
    """``(result like _npt, "")`` from the finished NPT run ``md/<T>K``, or ``(None, why not)``.  The mean cell of its production part is
    scaled to the repetitions of the anchor; everything that would make it another crystal or another potential is refused."""
    from heatup.analyze.trajectory import load_trajectory, run_mdstats, run_symmetry
    from heatup.core.layout import read_json
    if int(round(T)) not in ledger.md_temperatures(phase):
        return None, f"no MD run at {T:g} K"
    sim = phase.md_run(T)
    meta, cell = read_json(os.path.join(sim, "md.json")) or {}, read_json(os.path.join(phase.md_dir, "cell.json")) or {}
    rec = ledger.read_manifest(phase, "md", T)
    if str(meta.get("ensemble", "")).upper() != "NPT" or not cell.get("repetitions"):
        return None, "not an NPT run of HeatUp"
    if rec is None or rec.get("fingerprint", {}).get("md.pressure_GPa") != P_GPa:
        return None, "other or unknown pressure"
    if rec.get("inputs", {}).get(os.path.basename(phase.contcar)) != ledger.file_hash(phase.contcar):
        return None, "made from another relaxed cell"
    if str(meta.get("calculator", "?")).rsplit(":", 1)[0] != calculator_label(phase.material).rsplit(":", 1)[0]:      # the precision may differ
        return None, "another potential"
    st = run_mdstats(phase, T)
    th = (st or {}).get("thermo") or {}
    if not (th.get("Epot_eV") or {}).get("mean") or int(meta.get("n_atoms", 0)) != cell.get("n_atoms"):
        return None, "no thermodynamic averages"
    if (run_symmetry(phase, T) or {}).get("changed"):
        return None, "the space group changed during the run"
    h = load_trajectory(sim).production().cell
    mean = h.mean(0) / np.asarray(cell["repetitions"], float)[:, None] * np.asarray(reps, float)[:, None]
    strain = np.abs(np.linalg.solve(np.asarray(relaxed_cell), mean) - np.eye(3)).max()
    if strain > 0.1:
        return None, f"cell strained by {100 * strain:.0f}%"
    vol = np.abs(np.linalg.det(h))
    q = max(1, len(vol) // 4)
    return {"V_mean_A3": th["V_A3"]["mean"], "V_std_A3": th["V_A3"]["std"], "Epot_mean_eV": th["Epot_eV"]["mean"],
            "V_drift_rel": float((vol[-q:].mean() - vol[:q].mean()) / vol.mean()), "cell": mean, "n_atoms": int(meta["n_atoms"]),
            "source": f"md/{int(round(T))}K"}, ""


def _ramp(atoms, T1: float, T2: float, steps: int, P_GPa: float, rng) -> None:
    """NPT from *T1* to *T2* in stages of 500 steps."""
    n = max(1, steps // 500)
    for k in range(n):
        dyn = _dyn(atoms, T1 + (T2 - T1) * (k + 0.5) / n, rng, stress=-P_GPa * GPA_TO_EV_A3)
        for _ in range(max(1, steps // n)):
            dyn.step()


def _inherent(atoms, cell, potential) -> tuple[float, np.ndarray]:
    """Energy (eV) and positions after relaxing the atoms in *cell* (the relaxed one, so that energies of two starts compare)."""
    from ase.optimize import FIRE
    a = atoms.copy()
    a.set_cell(cell, scale_atoms=True)
    a.calc = potential
    FIRE(a, logfile=None).run(fmax=0.02, steps=500)
    return float(a.get_potential_energy()), a.positions.copy()


def _anneal(phase: PhaseDir, potential, T_hot: float, T: float, P_GPa: float, rng, say):
    """``(atoms at T, energy per atom of their minimum relative to the relaxed structure in eV)``: the crystal heated to *T_hot* and cooled to
    *T*, or the relaxed one (shaken, so that it leaves a saddle) if that ends in the deeper minimum."""
    atoms, _ = build_ti_cell(phase)
    n, cell, steps = len(atoms), atoms.cell.array.copy(), cfg.ti.anneal_steps
    atoms.calc = potential
    e0 = float(atoms.get_potential_energy())
    shaken = atoms.copy()
    shaken.positions += rng.normal(0.0, 0.05, shaken.positions.shape)
    e_shaken, x = _inherent(shaken, cell, potential)
    MaxwellBoltzmannDistribution(atoms, temperature_K=T_hot, rng=rng)
    Stationary(atoms)
    _ramp(atoms, T_hot, T_hot, steps // 3, P_GPa, rng)
    _ramp(atoms, T_hot, T, steps - steps // 3, P_GPa, rng)
    e_hot, _ = _inherent(atoms, cell, potential)
    say(f"  minimum below the relaxed structure: {1e3 * (e_shaken - e0) / n:.1f} meV/atom shaken, {1e3 * (e_hot - e0) / n:.1f} heated to {T_hot:g} K and cooled to {T:g} K")
    if e_shaken < e_hot - 1e-4 * n:
        shaken.set_cell(cell)
        shaken.positions = x
        shaken.calc = potential
        MaxwellBoltzmannDistribution(shaken, temperature_K=T, rng=rng)
        Stationary(shaken)
        return shaken, (e_shaken - e0) / n
    return atoms, (e_hot - e0) / n


def _anchor(phase: PhaseDir, potential, T: float, P_GPa: float, rng, say, start=None) -> dict:
    """The simulations of the anchor at one temperature.  ``hop`` (why the crystal did not stay) or everything the free energy needs.
    *start*: annealed atoms with velocities (their cells are not copies of each other any more: one big cell for the phonons)."""
    c = cfg.ti
    atoms, reps = build_ti_cell(phase)
    relaxed_cell = atoms.cell.array.copy()
    say(f"{T:g} K: {len(atoms)} atoms (reps {reps}{'' if start is None else ', annealed'})")
    if start is None:
        MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=rng)
        Stationary(atoms)
    else:
        atoms = start.copy()
    atoms.calc = potential
    npt, why = _cell_from_md(phase, T, reps, P_GPa, relaxed_cell) if c.reuse_md and start is None else (
        None, "ti.reuse_md is off" if start is None else "annealed")
    if npt is None:
        say(f"  own NPT run ({why})")
        npt = {**_npt(atoms, T, P_GPa * GPA_TO_EV_A3, rng, say), "n_atoms": len(atoms), "source": "npt"}
    else:
        say(f"  mean cell and enthalpy from {npt['source']} ({npt['n_atoms']} atoms)")
        atoms.set_cell(npt["cell"], scale_atoms=True)
    out = {"T": T, "atoms": atoms, "reps": reps, "npt": npt, "hop": None}
    try:
        out["ref"] = _reference(atoms, T, rng, say, reps if start is None else (1, 1, 1))
        if "ref" not in out["ref"]:
            return {**out, "hop": f"{out['ref']['movers']} atom(s) moved up to {out['ref']['max_drift_A']:.2f} A"}
        out["cycles"] = []
        for i in range(max(1, c.n_repeats)):
            x = _cycle(atoms, potential, out["ref"]["ref"], T, rng, say, i, out["ref"]["r0"])
            movers, err = hop_error(x["shift_A"], T) if x["shift_A"] is not None else (0, 0.0)
            if movers:
                say(f"  {movers} atom(s) up to {x['shift_A'].max():.2f} A from their sites before or after the switching")
            if err > c.max_hop_error_eV:
                return {**out, "hop": f"{movers} atom(s) up to {x['shift_A'].max():.2f} A from their sites around the switching"}
            diss = 1e3 * 0.5 * (x["W_forward_eV"] + x["W_backward_eV"]) / len(atoms)
            if (movers or out["ref"]["movers"] or start is not None) and abs(diss) > c.max_dissipation_meV:
                return {**out, "hop": f"the switching was not reversible ({diss:.1f} meV/atom): an atom hopped during it"}
            out["cycles"].append(x)
        return out
    finally:
        atoms.calc = None


def run_frenkel_ladd(phase_dir, device: str = "cpu", force: bool = False) -> None:
    phase = PhaseDir.of(phase_dir)
    c = cfg.ti
    out = os.path.join(phase.ti_dir, "frenkel_ladd.json")
    if not force and os.path.exists(out) and ledger.is_fresh(phase, "frenkel_ladd"):
        log.info("[cached] %s/ti (up to date, not recomputed)", phase.tag)
        return
    if not phase.has_relaxation():
        raise FileNotFoundError(f"{phase.tag}: converged relaxation required first")
    P_GPa = float(cfg.md.pressure_GPa)
    os.makedirs(phase.ti_dir, exist_ok=True)
    say = _Log(os.path.join(phase.ti_dir, "ti.log"))
    temperatures, skipped = ati.anchor_temperatures(phase)
    say(f"Frenkel-Ladd {phase.tag}: P = {P_GPa:g} GPa, {calculator_label(phase.material)}; anchor at "
        + ", else ".join(f"{t:g}" for t in temperatures) + " K" + "".join(f"; not {k:g} K: {v}" for k, v in skipped.items()))
    rng = np.random.default_rng(c.seed)
    potential = build_calculator(device, material=phase.material)
    t0 = time.time()
    tried = [{"T_K": k, "reason": v} for k, v in skipped.items()]
    state, depth, T_hot = None, 0.0, min(ati.hot_runs(phase), default=float(c.T_ref))
    todo = list(temperatures)
    try:
        while todo:
            T = todo[0]
            if state is None and c.anneal_steps and (skipped or tried):
                state, depth = _anneal(phase, potential, max(T_hot, T), T, P_GPa, rng, say)
                T_state = T
            elif state is not None and T < T_state:
                _ramp(state, T_state, T, c.anneal_steps // 3, P_GPa, rng)
                T_state = T
            r = _anchor(phase, potential, T, P_GPa, rng, say, state)
            if r["hop"] is None:
                break
            tried.append({"T_K": T, "reason": r["hop"] + ("" if state is None else ", after annealing")})
            if state is not None or not c.anneal_steps or len(todo) > 1 and T >= T_hot:
                todo.pop(0)                                    # else: the same temperature again, annealed
    finally:
        release_calculator(potential)
        say.close()
    common = {"T_ref_K": T, "T_ref_requested_K": float(c.T_ref), "tried": tried, "pressure_GPa": P_GPa, "supercell": r["reps"],
              "annealed": state is not None, "minimum_below_relaxed_eV_per_atom": depth, "n_atoms": len(r["atoms"]), "calculator": calculator_label(phase.material), "seed": c.seed, "wall_s": time.time() - t0,
              "meta": provenance.stamp("thermodynamic_integration")}
    if r["hop"] is not None:
        why = "; ".join(f"{x['T_K']:g} K: {x['reason']}" for x in tried)
        write_json(out, {"valid": False, "invalid_reasons": [f"no temperature found at which the atoms stay on their sites ({why}): "
                                                             "diffusion, turning groups or a transformation - anchor another phase, or add lower ti.T_ref_lower"], "flags": [], **common})
        ledger.record(phase, "frenkel_ladd")
        log.info("%s: INVALID anchor: %s", phase.tag, why)
        return

    atoms, npt, ref_d, cycles = r["atoms"], r["npt"], r["ref"], r["cycles"]
    n, ref = len(atoms), ref_d["ref"]
    est = ati.frenkel_ladd_estimate([x["W_forward_eV"] for x in cycles], [x["W_backward_eV"] for x in cycles])
    F_E = ref.free_energy(T)
    V = float(np.abs(np.linalg.det(npt["cell"])))
    P = P_GPa * GPA_TO_EV_A3
    F = F_E - est["dF_eV"]
    G = (F + P * V) / n
    nh = npt["n_atoms"]                                        # atoms of the run that gave <E_pot> and <V>
    H_ref = (npt["Epot_mean_eV"] + 0.5 * (3 * nh - 3) * KB_EV * T + P * npt["V_mean_A3"]) / nh

    flags = []
    if T < c.T_ref:
        why = "; ".join(f"{x['T_K']:g} K: {x['reason']}" for x in tried)
        flags.append(f"TI anchor: at {T:g} K instead of {c.T_ref:g} K ({why})")
    movers, err = max([(ref_d["movers"], ref_d["movers"] * KB_EV * T * np.log(2.0) / n), *(hop_error(x["shift_A"], T) for x in cycles if x["shift_A"] is not None)])
    if movers:
        flags.append(f"TI anchor: {movers} atom(s) flip between positions at {T:g} K: G uncertain by up to {1e3 * err:.1f} meV/atom")
    if depth < -0.002:
        flags.append(f"TI anchor: the relaxed structure is no minimum: {-1e3 * depth:.0f} meV/atom lower after "
                     "leaving its symmetry - its 0 K hull distance is too high by that")
    try:
        sg_relaxed = spacegroup(read_structure(phase.contcar), 1e-3)
        avg = atoms.copy()
        avg.positions = ref_d["r0"]
        avg.wrap()
        sg_avg = spacegroup(avg, c.symprec_avg)
        if sg_avg[0] != sg_relaxed[0] and state is None:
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
    if c.reference == "auto" and ref.kind != "phonons":
        flags.append(f"TI anchor: Einstein crystal used instead of the phonons ({ref_d['info']['note']})")
    if abs(npt["V_drift_rel"]) > 0.01:
        flags.append(f"TI anchor: volume drifts by {100 * npt['V_drift_rel']:.1f}% during NPT: increase ti.npt_steps")
    if abs(P_GPa - cfg.relax.pressure_GPa) > 1e-9:
        flags.append(f"TI anchor: md.pressure_GPa = {P_GPa:g} differs from relax.pressure_GPa = {cfg.relax.pressure_GPa:g}")

    np.savez_compressed(os.path.join(phase.ti_dir, "switching.npz"),
                        **{f"{k}_{i}": x[k] for i, x in enumerate(cycles) for k in ("lam_f", "du_f", "lam_b", "du_b")})
    write_json(out, {
        "valid": True, "invalid_reasons": [], "flags": flags, **common,
        "G_ref_eV_per_atom": G, "F_ref_eV_per_atom": F / n, "H_ref_eV_per_atom": H_ref, "H_from": npt["source"], "H_n_atoms": nh,
        "reference": ref_d["info"], "F_reference_eV_per_atom": F_E / n, "dF_eV_per_atom": est["dF_eV"] / n,
        "dF_std_eV_per_atom": None if est["dF_std_eV"] is None else est["dF_std_eV"] / n,
        "dissipation_meV_per_atom": diss, "n_repeats": est["n_repeats"],
        "work": [{"forward_eV": x["W_forward_eV"], "backward_eV": x["W_backward_eV"]} for x in cycles],
        "V_A3_per_atom": V / n, "V_std_A3_per_atom": npt["V_std_A3"] / nh, "V_drift_rel": npt["V_drift_rel"],
        "cell": npt["cell"].tolist(), "Epot_mean_eV_per_atom": npt["Epot_mean_eV"] / nh,
        "springs_eV_A2": ref_d["k_eV_A2"], "msd_A2": ref_d["msd_A2"], "max_site_drift_A": ref_d["max_drift_A"],
        "max_site_shift_switching_A": max((float(x["shift_A"].max()) if x["shift_A"] is not None else 0.0) for x in cycles),
        "n_atoms_moved": movers, "hop_error_eV_per_atom": err,
        "spacegroup_relaxed": sg_relaxed, "spacegroup_average": sg_avg,
        "steps": {"npt": 0 if npt["source"] != "npt" else c.npt_steps, "equil": c.equil_steps, "switch_equil": c.switch_equil_steps,
                  "switch": c.switch_steps, "spring_equil": c.spring_equil_steps},
        "timestep_fs": c.timestep_fs or cfg.md.timestep_fs, "T_tau_fs": c.T_tau_fs,
    })
    ledger.record(phase, "frenkel_ladd")
    log.info("%s: G(%g K) = %.5f eV/atom (dissipation %.3f meV/atom)", phase.tag, T, G, diss)


def complete_ladder(phases, temperatures, device: str | None = None, rounds: int = 3) -> None:
    """MD runs that the integration from the anchor to the operating temperature still needs, for every phase on its own
    (``analyze.ti.missing_temperatures``: the top of the path, or an interval in which H(T) changes too much).  *temperatures*: one for all, or
    ``{tag: T}``."""
    from heatup.compute.execute import run_plan
    from heatup.prepare.plan import extend_plan
    for _ in range(rounds):
        todo = []
        for p in map(PhaseDir.of, phases):
            T = temperatures[p.tag] if isinstance(temperatures, dict) else temperatures
            plan = ledger.read_plan(p)
            extra = [] if plan is None or plan.pruned else ati.missing_temperatures(p, float(T))
            if extra:
                log.info("%s: MD added at %s K for the integration of H(T)", p.tag, ", ".join(f"{t:g}" for t in extra))
                extend_plan(p, ["md"], extra)
                todo.append(p)
        if not todo:
            return
        run_plan(todo, device=device, steps=["md"], include_competing=False)
