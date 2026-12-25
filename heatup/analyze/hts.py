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

Mobile ions: the anchor (:func:`gibbs_nodes`).  Where a species flows, S from the spectrum is wrong but H is still exact.  If the
same phase also has an MD run at a LOWER temperature at which nothing flows, G there is right, and Gibbs-Helmholtz carries it up
with the measured enthalpies alone, across the onset of diffusion::

    G(T)/T = G(T_a)/T_a - int_{T_a}^{T} H/T'^2 dT'            T_a = highest MD temperature without flowing ions

No extra calculation: a temperature series of the diffusion screening is enough.  Exact test (ions in a periodic potential,
``tests/test_hts.py``; barriers 0.10 / 0.15 / 0.25 eV at 800 K): plain H-TS -243 / -147 / -45 meV per ion, anchored +2.8 / +1.9 /
-2.5 with a run every 100 K, +20 / +7 / -2 with only the two end points.  :func:`gibbs_nodes` returns an estimate of the integration
error (a jump of H anywhere between two runs); above ``gates.hts_anchor_eV`` the verdict is refused and the gap named.

Checks (:func:`unreliable`), all at the temperature of the verdict:
    * a species diffuses (``mdstats``) or has weight near w = 0 (``vdos``, ``gates.hts_soft_frac``) and there is no anchor below
    * EVERY species flows: molten or decomposed, no longer this phase (an anchor does not help)
    * the structure transformed during the run (with mobile ions: their framework did)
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


def flowing_species(p: dict) -> dict[str, str]:
    """``{species: why}`` of the species whose entropy is not in their spectrum, for one entry of :func:`points`."""
    from heatup.analyze.vibrations import framework_zero_fraction
    g = cfg.gates
    flows = {sp: "diffuses" for sp, d in p["diffusion"].items() if d.get("mobile")}
    for sp in cfg.analysis.mobile_species:                 # declared mobile, and already on the move (hops, rotating anions) in this run
        msd = p["diffusion"].get(sp, {}).get("msd_end_A2") or 0.0
        if msd > 0.25 * cfg.analysis.msd_mobile_A2:
            flows.setdefault(sp, f"hops (mean-square displacement {msd:.1f} A^2)")
    window = max(g.zero_window_meV, 1.5 * p["vdos"]["resolution_meV"])
    for sp, z in framework_zero_fraction(p["vdos"], window, [])[1].items():
        if z >= g.hts_soft_frac:
            flows.setdefault(sp, f"has {100 * z:.1f}% of its spectrum near zero frequency")
    return flows


#: error of a plain H-TS value where nothing flows, eV/atom (finite trajectory): MgO against thermodynamic integration, MACE,
#: 300-900 K: 0.02-2.7 meV/atom; exactly solvable anharmonic sites: 1-2 meV/atom
ANCHOR_ERROR_eV = 0.003


def _diffusing(flows: dict[str, str]) -> list[str]:
    """Those of :func:`flowing_species` that travel (mean-square displacement), not just have soft spectra (rotating anions, short runs)."""
    return [sp for sp, why in flows.items() if why == "diffuses"]


def _displaced(flows: dict[str, str]) -> list[str]:
    """Those whose displacement says nothing about the framework: they diffuse or hop."""
    return [sp for sp, why in flows.items() if why.startswith(("diffuses", "hops"))]


def _step_error(T1: float, ex1: float, T2: float, ex2: float, T: float) -> float:
    """Largest error at *T* of integrating H between two runs with a straight line (see :func:`anchored_gibbs`)."""
    return 0.5 * abs(ex2 - ex1) * T * (1 / T1 - 1 / T2)


def anchored_gibbs(T, H, G_classical, direct) -> list[dict]:
    """Pure function behind :func:`gibbs_nodes`.  *direct*: is the entropy of that run usable?  Per run ``{"T", "G", "anchor_T",
    "error"}``: G_classical itself where *direct*, else carried up by Gibbs-Helmholtz from the highest direct run below
    (``anchor_T``; ``None`` if there is none: G is then the plain, too low, H-TS value).

    ``error`` (eV/atom) is an estimate with two parts.  Integration: H is measured only at the runs, and between two of them the
    part beyond the 3 kT of a harmonic crystal may rise anywhere (a superionic transition is a step), H_ex between its two end
    values.  Anchor: whatever is wrong with G there (:data:`ANCHOR_ERROR_eV`) arrives multiplied by T / T_anchor, so an anchor
    far below the operating temperature is a poor one."""
    from heatup.analyze.ti import gibbs_helmholtz
    T, H, G = (np.asarray(a, float) for a in (T, H, G_classical))
    ex = H - MODES_PER_ATOM * KB_EV * T
    out = []
    for j in range(len(T)):
        below = [i for i in range(j) if direct[i]]
        if direct[j] or not below:
            out.append({"T": float(T[j]), "G": float(G[j]), "anchor_T": None, "error": 0.0})
            continue
        a = below[-1]
        g = float(gibbs_helmholtz(T[a], G[a], T[a:j + 1], H[a:j + 1], [T[j]])[0])
        err = ANCHOR_ERROR_eV * T[j] / T[a] + sum(_step_error(T[k], ex[k], T[k + 1], ex[k + 1], T[j]) for k in range(a, j))
        out.append({"T": float(T[j]), "G": g, "anchor_T": float(T[a]), "error": float(err)})
    return out


def gibbs_nodes(phase, pts: list[dict] | None = None) -> list[dict]:
    """:func:`anchored_gibbs` for the MD runs of *phase* (same order as :func:`points`) + ``flows`` and ``molten`` of each run.
    A run in which every species DIFFUSES (its spectrum alone does not decide that: soft or short runs) is not anchored: it is no longer this crystal."""
    pts = points(phase) if pts is None else pts
    flows = [flowing_species(p) for p in pts]
    nodes = anchored_gibbs([p["T"] for p in pts], [p["H"] for p in pts], [p["G_classical"] for p in pts], [not f for f in flows])
    for n, p, f in zip(nodes, pts, flows):
        n["flows"], n["molten"] = f, len(_diffusing(f)) == len(p["vdos"]["partial"])
        if n["molten"]:
            n.update(G=p["G_classical"], anchor_T=None, error=0.0)
    return nodes


def f_vib_hts(phase, T) -> np.ndarray:
    """Contribution ``G(T) - H0`` (eV/atom), so that ``H0 + contribution = G``.

    Runs with mobile ions enter with their anchored G (:func:`gibbs_nodes`); the correction is interpolated linearly between runs.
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
    shift = np.array([0.0] + [n["G"] - p["G_classical"] for n, p in zip(gibbs_nodes(phase, pts), pts)])
    return U + interpolate_f_vib([(p["T"], p["modes"]) for p in pts], T) + np.interp(T, Tn, shift)


def _framework_transformed(m: dict, flows) -> list[str]:
    """Did the ions that do NOT flow leave their basin?  (``trajectory.transition_metrics``, thresholds of ``cfg.gates``)"""
    g = cfg.gates
    out = [f"{sp} framework displaced by {v['rms_A']:.2f} A rms" for sp, v in m["per_species"].items()
           if sp not in flows and v["rms_A"] > g.transition_rms_A]
    if m["cell_shape_strain"] > g.cell_shape_strain:
        out.append(f"cell shape strain {m['cell_shape_strain']:.3f}")
    if abs(m["cell_volume_change"]) > g.cell_volume_change:
        out.append(f"volume change {100 * m['cell_volume_change']:+.1f}%")
    return out


#: start of the reasons that mean "G is too LOW" (hopping entropy counted as soft phonons): the only error with a known sign
TOO_LOW = "G too low: "


def unreliable(phase, T: float) -> list[str]:
    """Why the H-TS free energy of *phase* at *T* must not decide anything ([] = it may).  Reasons that start with
    :data:`TOO_LOW` have a known sign: the true G is higher, so a phase that is unstable even so is unstable."""
    from heatup.analyze.gates import transition_verdict
    from heatup.analyze.trajectory import run_transition
    phase, g = PhaseDir.of(phase), cfg.gates
    pts = points(phase)
    nodes = gibbs_nodes(phase, pts)
    temps = np.array([p["T"] for p in pts])
    out: list[str] = []
    if T < temps.min() - 1.0 or T > temps.max() + 1.0:
        out.append(f"no MD run at or around {T:g} K (runs: {', '.join('%g' % t for t in temps)} K)")
    lo, hi = temps[temps <= T + 1.0], temps[temps >= T - 1.0]
    used = {lo.max() if lo.size else temps.min(), hi.min() if hi.size else temps.max()}      # the runs G(T) is built from
    for p, n in zip(pts, nodes):
        if p["T"] not in used:
            continue
        flows, at = n["flows"], f"{p['T']:g} K"
        if not flows:
            status, notes = transition_verdict(run_transition(phase, p["T"]))
            if status == STATUS_FAIL:
                out.append(f"the structure transformed at {at} ({'; '.join(notes)})")
            continue
        if n["molten"]:
            out.append(f"every species diffuses at {at}: molten or decomposed, no longer this crystal")
            continue
        moved = _framework_transformed(run_transition(phase, p["T"]), _displaced(flows))
        if moved:
            out.append(f"the framework transformed at {at} ({'; '.join(moved)})")
        if n["anchor_T"] is None:
            out += [f"{TOO_LOW}{sp} {why} at {at}: the entropy of hopping ions is not in its phonons "
                    "(add an MD run at a lower temperature, where nothing hops: it anchors G)" for sp, why in flows.items()]
        elif n["error"] > g.hts_anchor_eV:
            out.append(f"the MD runs between {n['anchor_T']:g} and {at} are too far apart to integrate H(T) "
                       f"(+-{1e3 * n['error']:.0f} meV/atom): add one in between")
    ok = [p for p, n in zip(pts, nodes) if not n["flows"]]                    # Gibbs-Helmholtz tests the entropy: only where it is used
    if len(ok) > 1:
        t, ex = [p["T"] for p in ok], [p["H"] - MODES_PER_ATOM * KB_EV * p["T"] for p in ok]
        for i, x in enumerate(consistency(t, [p["H"] for p in ok], [p["G_classical"] for p in ok])):
            slack = _step_error(t[i], ex[i], t[i + 1], ex[i + 1], t[i + 1])         # two distant runs do not test the entropy that sharply
            if abs(x) > g.hts_consistency_eV + slack and t[i] <= T + 1.0:
                out.append(f"entropy inconsistent with H(T) between {t[i]:g} and {t[i + 1]:g} K ({1e3 * x:+.1f} meV/atom)")
    return out


def flags(phase) -> list[str]:
    """Quality notes that do not forbid a verdict (shown by ``thermo.free_energy``)."""
    out = []
    pts = points(phase)
    for n in gibbs_nodes(phase, pts):
        if n["anchor_T"] is not None:
            out.append(f"H-TS: {', '.join(n['flows'])} mobile at {n['T']:g} K; G carried up from {n['anchor_T']:g} K with the measured "
                       f"H(T) (+-{1e3 * n['error']:.0f} meV/atom)")
    for p in pts:
        if p["drift_eV"] > 0.002:
            out.append(f"H-TS: E_pot drifts {1e3 * p['drift_eV']:.1f} meV/atom during the {p['T']:g} K run (not equilibrated)")
        if p["ensemble"] != "NPT":
            out.append(f"H-TS: the {p['T']:g} K run is {p['ensemble']}: energy at that fixed volume, not at constant pressure")
    return out
