"""heatup.analyze.hts  --  vibrational model ``H-TS``: free energy from ONE MD run per temperature
==================================================================================================
Replaces the model ``anharmonic`` / ``VDOS`` of versions <= 0.5.0, which put the MD phonons into the harmonic free energy::

    old:  G = H0 + F_harm[w(T)]             energy ASSUMED harmonic (H0 + 3 kT per atom), entropy from the MD phonons
    now:  G = <H>_MD - T S[w(T)]            energy MEASURED in the MD,                    entropy from the MD phonons

Temperature-dependent frequencies may be used in the harmonic ENTROPY but not in the harmonic FREE ENERGY, where the
anharmonic shift is counted twice (Allen, Phys. Rev. B 92, 064106 (2015)).  No 0 K phonons are needed, so imaginary
harmonic branches are no obstacle.

Per atom, from the NPT run ``md/<T>K`` (nothing extra is computed: the run of the diffusion analysis serves)::

    H     = <E_pot> + 3/2 kT + P <V>                     ``mdstats``  (3N - 3 degrees of freedom, see below)
    T S   = kT sum_i w_i [1 - ln(h w_i / kT)]            ``vdos``     (classical, like the MD; sum w_i = 3)
    G     = H - T S + (F_Q - F_cl)[w(T)]                 last term: zero-point energy and quantum statistics

Accuracy.  H is exact for the potential.  S is an ESTIMATE that assumes every atom vibrates in one well: it fails when ions
hop, where G comes out too LOW (the phase looks too stable).  :func:`unreliable` says so, and the hull then refuses to decide
(``hull.assess_thermodynamic_stability``): such a phase belongs to the model ``TI``.  Known bias: a velocity spectrum of
finite length is slightly broadened, <ln w> is ~0.016 too high and G ~2.5 meV/atom too high at 600 K (EMT Cu); it is similar
for every phase, so most of it cancels in a hull.  All phases of a hull must therefore use this model, never a mixture.
Earlier test of the same expression (EMT Cu, 64 atoms): +4/+12/+20 meV/atom against the quasi-harmonic G at 300/600/900 K.

Checks (:func:`unreliable`), all at the temperature of the verdict:
    * a species diffuses (``mdstats``) or has weight near w = 0 (``vdos``, ``gates.hts_soft_frac``)
    * the structure transformed during the run
    * with two or more MD temperatures: G(T) must obey Gibbs-Helmholtz, G(T2)/T2 - G(T1)/T1 = - int H/T^2 dT, whose right side
      does not involve S.  A mismatch above ``gates.hts_consistency_eV`` means that S is wrong.  (Blind to an error of S
      that is the same at all temperatures.)
    * the temperature lies outside the MD runs
"""
from __future__ import annotations

import logging
import os

import numpy as np

from heatup.analyze.terms import f_vib_classical, md_dof, quantum_correction, u0_from_md
from heatup.core import ledger
from heatup.core.config import GPA_TO_EV_A3, KB_EV, MODES_PER_ATOM, STATUS_FAIL, cfg
from heatup.core.layout import PhaseDir, read_json

log = logging.getLogger("heatup")


# =================================================================================================================
# pure functions
# =================================================================================================================

def h_minus_ts(epot_mean_eV: float, n_atoms: int, T: float, omega_meV, weight, pv_eV_per_atom: float = 0.0,
               n_dof: int | None = None) -> dict:
    """``{"G", "G_classical", "H", "TS", "quantum"}`` in eV/atom from the averages of one MD run.

    ``epot_mean_eV``: mean potential energy of the whole cell; ``omega_meV`` (> 0), ``weight``: MD spectrum (rescaled to 3 modes
    per atom); ``n_dof``: degrees of freedom of the run (default 3N - 3, centre of mass at rest).  The missing 3 degrees of
    freedom are added back at the equipartition value, so that H and S both refer to 3 modes per atom.  For an NPT run pass
    ``terms.md_dof(n, 6)``: the fluctuating cell holds 3 kT that do not belong to the crystal."""
    om, w = np.asarray(omega_meV, float), np.asarray(weight, float)
    w = w * (MODES_PER_ATOM / w.sum())
    kT = KB_EV * float(T)
    H = u0_from_md(epot_mean_eV, n_atoms, T, n_dof) + MODES_PER_ATOM * kT + pv_eV_per_atom
    TS = MODES_PER_ATOM * kT - float(f_vib_classical(om, w, T)[0])
    q = float(quantum_correction(om, w, T)[0])
    return {"G": H - TS + q, "G_classical": H - TS, "H": H, "TS": TS, "quantum": q}


def consistency(T, H, G_classical) -> np.ndarray:
    """Gibbs-Helmholtz test between neighbouring temperatures (eV/atom, one value per interval):
    ``G(T2) - [G(T2) predicted from G(T1) and H(T) alone]``.  Zero if the entropy behind G is right."""
    from heatup.analyze.ti import gibbs_helmholtz
    T, H, G = (np.asarray(a, float) for a in (T, H, G_classical))
    return np.array([G[i + 1] - gibbs_helmholtz(T[i], G[i], T[i:i + 2], H[i:i + 2], [T[i + 1]])[0] for i in range(len(T) - 1)])


# =================================================================================================================
# one phase
# =================================================================================================================

def points(phase) -> list[dict]:
    """One entry per finished MD run (ascending T): the terms of :func:`h_minus_ts`, the normalised spectrum (``modes``) and
    what the checks need.  Analyses that are missing are computed (cached, no calculator)."""
    from heatup.analyze.thermo import MissingData, ModeSet
    from heatup.analyze.trajectory import run_mdstats, run_vdos
    phase = PhaseDir.of(phase)
    plan = ledger.read_plan(phase)
    P_GPa = (plan.options if plan else {}).get("md.pressure_GPa", cfg.md.pressure_GPa)
    out = []
    for t in sorted(ledger.md_temperatures(phase)):
        st, v = run_mdstats(phase, float(t)), run_vdos(phase, float(t))
        meta = read_json(os.path.join(phase.md_run(t), "md.json")) or {}
        th = (st or {}).get("thermo") or {}
        if not v or not th.get("Epot_eV") or not np.isfinite(th["Epot_eV"]["mean"]):
            raise MissingData(f"{phase.tag} {t}K: no potential energies or no spectrum in md/{t}K (H-TS needs both)")
        n = int(meta["n_atoms"]) if meta.get("n_atoms") else int(sum(p["n_atoms"] for p in v["partial"].values()))
        om, w = v["modes"].physical()
        w = w * (MODES_PER_ATOM / w.sum())
        pv = float(P_GPa) * GPA_TO_EV_A3 * th["V_A3"]["mean"] / n
        ens = str(meta.get("ensemble", "NPT")).upper()
        out.append({"T": float(t), "n_atoms": n,
                    **h_minus_ts(th["Epot_eV"]["mean"], n, t, om, w, pv, md_dof(n, 6 if ens == "NPT" else 0)),
                    "modes": ModeSet(om, w, source="anharmonic"), "vdos": v, "diffusion": st.get("diffusion") or {},
                    "drift_eV": abs(th["Epot_eV"]["drift_per_ps"]) * th["production_ps"] / n,
                    "ensemble": ens})
    if not out:
        raise MissingData(f"{phase.tag}: no finished MD run (step md): H-TS needs one at the operating temperature")
    return out


def f_vib_hts(phase, T) -> np.ndarray:
    """Contribution ``G(T) - H0`` (eV/atom), so that ``H0 + contribution = G``.

    Exact (as defined above) at the MD temperatures.  Between them the static part ``U0 = <E_pot> - 3/2 kT`` is interpolated
    linearly, through ``H0`` at 0 K, and the spectra as in ``thermo.interpolate_f_vib``; above the highest MD temperature the
    last slope of U0 is continued (for plots; a verdict there is refused by :func:`unreliable`)."""
    from heatup.analyze.thermo import interpolate_f_vib
    phase = PhaseDir.of(phase)
    pts = points(phase)
    T = np.atleast_1d(np.asarray(T, float))
    h0 = float((phase.energy() or {})["enthalpy_eV_per_atom"])
    Tn = np.array([0.0] + [p["T"] for p in pts])
    Un = np.array([0.0] + [p["H"] - MODES_PER_ATOM * KB_EV * p["T"] - h0 for p in pts])         # U0(T) + P<V> - H0
    U = np.interp(T, Tn, Un)
    hi = T > Tn[-1]
    U[hi] = Un[-1] + (Un[-1] - Un[-2]) / (Tn[-1] - Tn[-2]) * (T[hi] - Tn[-1])
    return U + interpolate_f_vib([(p["T"], p["modes"]) for p in pts], T)


def unreliable(phase, T: float) -> list[str]:
    """Why the H-TS free energy of *phase* at *T* must not decide anything ([] = it may)."""
    from heatup.analyze.gates import transition_verdict
    from heatup.analyze.trajectory import run_transition
    from heatup.analyze.vibrations import framework_zero_fraction
    phase, g = PhaseDir.of(phase), cfg.gates
    pts = points(phase)
    temps = np.array([p["T"] for p in pts])
    out: list[str] = []
    if T < temps.min() - 1.0 or T > temps.max() + 1.0:
        out.append(f"no MD run at or around {T:g} K (runs: {', '.join('%g' % t for t in temps)} K)")
    lo, hi = temps[temps <= T + 1.0], temps[temps >= T - 1.0]
    used = {lo.max() if lo.size else temps.min(), hi.min() if hi.size else temps.max()}      # the runs G(T) is built from
    for p in (p for p in pts if p["T"] in used):
        flows = {sp: "diffuses" for sp, d in p["diffusion"].items() if d.get("mobile")}
        window = max(g.zero_window_meV, 1.5 * p["vdos"]["resolution_meV"])
        for sp, z in framework_zero_fraction(p["vdos"], window, [])[1].items():
            if z >= g.hts_soft_frac:
                flows.setdefault(sp, f"has {100 * z:.1f}% of its spectrum near zero frequency")
        out += [f"{sp} {why} at {p['T']:g} K: the entropy of hopping ions is not in its phonons" for sp, why in flows.items()]
        if not flows:
            status, notes = transition_verdict(run_transition(phase, p["T"]))
            if status == STATUS_FAIL:
                out.append(f"the structure transformed at {p['T']:g} K ({'; '.join(notes)})")
    if len(pts) > 1:
        d = consistency(temps, [p["H"] for p in pts], [p["G_classical"] for p in pts])
        for i, x in enumerate(d):
            if abs(x) > g.hts_consistency_eV and temps[i] <= T + 1.0:
                out.append(f"entropy inconsistent with H(T) between {temps[i]:g} and {temps[i + 1]:g} K ({1e3 * x:+.1f} meV/atom)")
    return out


def flags(phase) -> list[str]:
    """Quality notes that do not forbid a verdict (shown by ``thermo.free_energy``)."""
    out = []
    for p in points(phase):
        if p["drift_eV"] > 0.002:
            out.append(f"H-TS: E_pot drifts {1e3 * p['drift_eV']:.1f} meV/atom during the {p['T']:g} K run (not equilibrated)")
        if p["ensemble"] != "NPT":
            out.append(f"H-TS: the {p['T']:g} K run is {p['ensemble']}: energy at that fixed volume, not at constant pressure")
    return out
