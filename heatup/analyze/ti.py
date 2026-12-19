"""heatup.analyze.ti  --  vibrational models ``TI`` / ``TI_quantum``: free energy by thermodynamic integration
================================================================================================================
Exact CLASSICAL Gibbs energy of the interatomic potential, without a phonon picture (works with imaginary harmonic
branches and strong anharmonicity), in two pieces:

1. **anchor** (compute step ``frenkel_ladd``, :mod:`heatup.compute.ti`): absolute G at ONE temperature ``ti.T_ref``.
   NPT at T_ref -> mean cell V; NVT at V -> mean positions r0 and one spring constant per species
   (k = 3 kT / <|u|^2>); then the potential U is switched into an Einstein crystal U_E and back
   (H(lambda) = (1-lambda) U + lambda U_E, Langevin BAOAB, smooth lambda(t))::

       F(T_ref, V) = F_E  -  (W_forward - W_backward) / 2          dissipation = (W_forward + W_backward) / 2
       G(T_ref)    = [F + P V] / N

   The springs act on displacements relative to the centre of mass (U_E = 1/2 sum k_i |u_i - u_cm|^2), so both
   Hamiltonians are translation invariant: no centre-of-mass singularity and no correction term.  Free energies are
   "internal" (3N - 3 degrees of freedom, centre of mass removed), the same convention as the MD (``Stationary``).

2. **temperature dependence** (no extra calculation): the NPT MD runs (step ``md``, the same runs as the diffusion
   and VDOS analysis) give H(T) = <E_pot>/N + 3/2 kT + P<V>/N, integrated with Gibbs-Helmholtz::

       G(T)/T = G(T_ref)/T_ref - int_{T_ref}^{T} H(T')/T'^2 dT'

   Finite size: both pieces are corrected to leading order in 1/N, so that they refer to 3 modes per atom like every other
   model.  H: the atoms hold 3N - 3 quadratic degrees of freedom and the fluctuating cell 6 more (``terms.md_dof``).
   G(T_ref): the 3 modes of the resting centre of mass are added back at the mean frequency of the Einstein crystal.

   H(T) is piecewise linear between the data points and integrated exactly; the classical limit H(0) = H0 (relaxed
   enthalpy) is the node at 0 K, so G(0) = H0.  No extrapolation: the hull's temperatures must lie inside the data.

Validity (all checked and reported as flags): the structure must hold and no atom may hop during the anchor (else the
result is marked invalid and the phase leaves the hull with the reason); the path T_ref -> T must be reversible (a
first-order transition shows up as a jump of H(T): flagged).  ``TI_quantum`` adds F_Q - F_cl of the harmonic modes
(zero-point energy and low-T quantum statistics; harmonic level, needs the ``harmonic`` step).

Plan the MD ladder from about T_ref to the top of the hull grid (``ladder``), for targets AND competitors.
"""
from __future__ import annotations

import dataclasses as dc
import logging
import os

import numpy as np

from heatup.core.config import KB_EV, KB_MEV, cfg
from heatup.core.layout import PhaseDir, read_json

log = logging.getLogger("heatup")

HBAR_EV_S = 6.582119569e-16                     # eV s
EV_PER_A2_AMU_TO_S2 = 1.602176634e-19 / (1e-20 * 1.66053906660e-27)   # eV/(A^2 amu) -> s^-2


class MissingData(Exception):
    pass


# =================================================================================================================
# pure functions
# =================================================================================================================

def switching_lambda(tau):
    """Smooth switching function lambda(tau), tau in [0, 1]: zero first..fourth derivatives at both ends
    (de Koning & Antonelli; Freitas, Asta & de Koning, Comput. Mater. Sci. 112, 333 (2016))."""
    t = np.asarray(tau, float)
    return t ** 5 * (70 * t ** 4 - 315 * t ** 3 + 540 * t ** 2 - 420 * t + 126)


@dc.dataclass
class EinsteinReference:
    """Springs on the displacements from ``r0`` relative to the centre of mass:  U_E = 1/2 sum_i k_i |w_i|^2,
    w_i = (r_i - r0_i) - sum_j m_j (r_j - r0_j) / M.  Positions must be unwrapped (continuous), as ASE MD keeps them."""
    r0: np.ndarray            # (N, 3) A
    k: np.ndarray             # (N,) eV/A^2
    masses: np.ndarray        # (N,) amu

    def __post_init__(self):
        self.r0 = np.asarray(self.r0, float)
        self.k = np.asarray(self.k, float)
        self.masses = np.asarray(self.masses, float)

    def displacements(self, pos) -> np.ndarray:
        d = np.asarray(pos, float) - self.r0
        return d - (self.masses[:, None] * d).sum(0) / self.masses.sum()

    def energy_forces(self, pos) -> tuple[float, np.ndarray]:
        w = self.displacements(pos)
        kw = self.k[:, None] * w
        e = 0.5 * float((kw * w).sum())
        f = -kw + (self.masses[:, None] / self.masses.sum()) * kw.sum(0)
        return e, f


def einstein_free_energy(masses_amu, k_eV_A2, T: float) -> float:
    """Classical free energy (eV, whole cell) of :class:`EinsteinReference` with the centre of mass removed:
    3 kT sum_{j>0} ln(hbar w_j / kT), w_j^2 the non-zero eigenvalues of M^-1/2 A^T diag(k) A M^-1/2 (A removes the
    mass-weighted mean; one zero mode per Cartesian direction).  Equal masses and springs: 3(N-1) kT ln(hbar w/kT)."""
    m = np.asarray(masses_amu, float)
    k = np.asarray(k_eV_A2, float)
    n = len(m)
    A = np.eye(n) - np.outer(np.ones(n), m) / m.sum()
    D = (A.T * k) @ A / np.sqrt(np.outer(m, m))
    ev = np.sort(np.linalg.eigvalsh(0.5 * (D + D.T)))
    if abs(ev[0]) > 1e-8 * ev[-1]:
        raise ValueError("Einstein reference: no translational zero mode")
    w = np.sqrt(ev[1:] * EV_PER_A2_AMU_TO_S2)                     # rad/s
    kT = KB_EV * T
    return 3.0 * kT * float(np.log(HBAR_EV_S * w / kT).sum())


def frenkel_ladd_estimate(w_forward, w_backward) -> dict:
    """``dF = F_E - F_U`` from forward (U -> E) and backward (E -> U) work of each repeat (eV, whole cell)."""
    wf, wb = np.atleast_1d(np.asarray(w_forward, float)), np.atleast_1d(np.asarray(w_backward, float))
    df = 0.5 * (wf - wb)
    diss = 0.5 * (wf + wb)
    return {"dF_eV": float(df.mean()), "dF_std_eV": float(df.std(ddof=1)) if len(df) > 1 else None,
            "dissipation_eV": float(diss.mean()), "n_repeats": int(len(df))}


def _segments(T_nodes, H_nodes):
    T = np.asarray(T_nodes, float)
    H = np.asarray(H_nodes, float)
    o = np.argsort(T)
    T, H = T[o], H[o]
    if np.any(np.diff(T) <= 0):
        raise ValueError("H(T): temperatures must be distinct")
    s = np.diff(H) / np.diff(T)                    # slope per segment
    c0 = H[:-1] - s * T[:-1]                       # H = c0 + s T on each segment
    return T, H, s, c0


def gibbs_helmholtz(T_ref: float, G_ref: float, T_nodes, H_nodes, T_out) -> np.ndarray:
    """G(T) (same units as H) from G(T_ref) and H(T) at *T_nodes* (piecewise linear, integrated exactly):
    G(T)/T = G_ref/T_ref - int_{T_ref}^{T} H/T'^2 dT'.  A node at T = 0 is allowed (classical limit, G(0) = H(0)).
    Raises ``ValueError`` if T_ref or a requested T lies outside the nodes (no extrapolation)."""
    T, H, s, c0 = _segments(T_nodes, H_nodes)
    T_out = np.atleast_1d(np.asarray(T_out, float))
    lo, hi = T[0], T[-1]
    if not (lo <= T_ref <= hi) or T_ref <= 0:
        raise ValueError(f"T_ref = {T_ref:g} K outside the H(T) data {lo:g}-{hi:g} K")
    if T_out.min() < lo - 1e-9 or T_out.max() > hi + 1e-9:
        raise ValueError(f"requested {T_out.min():g}-{T_out.max():g} K, H(T) data cover {lo:g}-{hi:g} K")

    def seg(t):
        return int(np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(s) - 1))

    def prim(t, k):                                 # antiderivative of H/T^2 on segment k (t > 0)
        return -c0[k] / t + s[k] * np.log(t)

    def integral(a, b):                             # int_a^b H/T^2, a, b > 0
        if a == b:
            return 0.0
        sign = 1.0
        if a > b:
            a, b, sign = b, a, -1.0
        tot, t = 0.0, a
        while t < b - 1e-12:
            k = seg(t + 1e-12)
            end = min(b, T[k + 1])
            tot += prim(end, k) - prim(t, k)
            t = end
        return sign * tot

    out = np.empty_like(T_out)
    for i, t in enumerate(T_out):
        if t <= 1e-12:
            out[i] = c0[0] if lo <= 0 else np.nan              # G(0) = H(0) (classical)
        else:
            out[i] = t * (G_ref / T_ref - integral(T_ref, t))
    return out


def heat_capacity_flags(T_nodes, H_nodes, factor: float) -> list[str]:
    """Segments where C_p = dH/dT exceeds *factor* x 3 kB per atom: a likely (first-order) transition on the path."""
    T, H, s, _ = _segments(T_nodes, H_nodes)
    out = []
    for k, sk in enumerate(s):
        if T[k] <= 0:
            continue
        cp = sk / KB_EV
        if cp > factor * 3.0:
            out.append(f"TI: H(T) rises steeply between {T[k]:g} and {T[k + 1]:g} K (C_p = {cp:.1f} kB/atom): "
                       "possible phase transition; G above it is only valid if the path is reversible "
                       "(check heating vs cooling, or anchor the high-T phase at the transition)")
    return out


def smooth_enthalpy(T_nodes, H_nodes, how: str | None = None, degree: int | None = None):
    """Nodes for :func:`gibbs_helmholtz`: the data themselves (``ti.h_fit = "linear"``) or a least-squares polynomial
    of H(T) on a 1 K grid (``"poly"``; needs more nodes than the degree)."""
    how = cfg.ti.h_fit if how is None else how
    degree = cfg.ti.h_poly_degree if degree is None else degree
    T, H = np.asarray(T_nodes, float), np.asarray(H_nodes, float)
    if how == "linear" or len(T) <= degree + 1:
        return T, H
    if how != "poly":
        raise ValueError(f"ti.h_fit = {how!r}: 'linear' or 'poly'")
    c = np.polyfit(T, H, degree)
    grid = np.unique(np.concatenate([np.arange(T.min(), T.max(), 1.0), [T.max()]]))
    return grid, np.polyval(c, grid)


def ladder(T_max: float, T_ref: float | None = None, dT: float = 100.0) -> list[float]:
    """MD temperatures for TI: T_ref, then every *dT* up to and including T_max (``cfg.plan.md_temperatures``)."""
    T_ref = cfg.ti.T_ref if T_ref is None else T_ref
    out = list(np.arange(T_ref, T_max + 1e-9, dT))
    if out[-1] < T_max:
        out.append(T_max)
    return [float(t) for t in out]


def classical_harmonic(omega_meV, weight, T) -> np.ndarray:
    """Classical harmonic F per atom (eV): sum w kT ln(w/kT); 0 at T = 0 (its limit)."""
    om, w = np.asarray(omega_meV, float), np.asarray(weight, float)
    T = np.atleast_1d(np.asarray(T, float))
    return np.array([0.0 if t <= 0 else float((w * KB_MEV * t * np.log(om / (KB_MEV * t))).sum()) * 1e-3 for t in T])


# =================================================================================================================
# readers (no calculator)
# =================================================================================================================

def load_frenkel_ladd(phase) -> dict | None:
    return read_json(os.path.join(PhaseDir.of(phase).ti_dir, "frenkel_ladd.json"))


def enthalpy_points(phase) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(T, H per atom, notes): the classical limit at 0 K (relaxed enthalpy), the anchor run at T_ref and every
    finished NPT MD run (``mdstats`` is computed on the fly if missing)."""
    from heatup.analyze.terms import md_dof, u0_from_md
    from heatup.analyze.trajectory import run_mdstats
    from heatup.core import ledger
    phase = PhaseDir.of(phase)
    fl = load_frenkel_ladd(phase) or {}

    def enthalpy(epot, v, n, t, cell_dof):                     # per atom, 3 modes per atom (finite size: module docstring)
        return u0_from_md(epot, n, t, md_dof(n, cell_dof)) + 3.0 * KB_EV * t + P * v / n

    e = phase.energy() or {}
    notes: list[str] = []
    P = float(fl.get("pressure_GPa", cfg.md.pressure_GPa)) / 160.21766208
    pts: dict[float, float] = {}
    if "enthalpy_eV_per_atom" in e:
        pts[0.0] = float(e["enthalpy_eV_per_atom"])
    if fl.get("H_ref_eV_per_atom") is not None:
        n = int(fl["n_atoms"])
        pts[float(fl["T_ref_K"])] = enthalpy(n * fl["Epot_mean_eV_per_atom"], n * fl["V_A3_per_atom"], n, float(fl["T_ref_K"]),
                                             1 if cfg.ti.hydrostatic else 6)
    for t in ledger.md_temperatures(phase):
        meta = read_json(os.path.join(phase.md_run(t), "md.json")) or {}
        if str(meta.get("ensemble", "")).upper() != "NPT":
            notes.append(f"md/{t}K is {meta.get('ensemble')}: TI needs NPT runs, skipped")
            continue
        st = run_mdstats(phase, float(t))
        th = (st or {}).get("thermo", {})
        if not th or th.get("Epot_eV") is None or th.get("V_A3") is None:
            notes.append(f"md/{t}K: no thermodynamic averages, skipped")
            continue
        h = enthalpy(th["Epot_eV"]["mean"], th["V_A3"]["mean"], int(meta["n_atoms"]), float(t), 6)
        pts[float(t)] = h                         # an MD run at T_ref replaces the anchor's shorter average
    T = np.array(sorted(pts))
    return T, np.array([pts[t] for t in T]), notes


def ti_gibbs(phase, T) -> dict:
    """G(T) per atom (classical) of *phase* and the evidence behind it.  Raises :class:`MissingData`."""
    phase = PhaseDir.of(phase)
    fl = load_frenkel_ladd(phase)
    if not fl:
        raise MissingData(f"{phase.tag}: ti/frenkel_ladd.json missing (step frenkel_ladd)")
    if not fl.get("valid", False):
        raise MissingData(f"{phase.tag}: Frenkel-Ladd anchor invalid: " + "; ".join(fl.get("invalid_reasons", [])))
    Tn, Hn, notes = enthalpy_points(phase)
    Tg, Hg = smooth_enthalpy(Tn, Hn)
    G_ref = float(fl["G_ref_eV_per_atom"]) + float(fl["F_einstein_eV_per_atom"]) / (int(fl["n_atoms"]) - 1)     # 3N - 3 -> 3N modes
    try:
        G = gibbs_helmholtz(float(fl["T_ref_K"]), G_ref, Tg, Hg, T)
    except ValueError as exc:
        raise MissingData(f"{phase.tag}: {exc} (plan MD temperatures with heatup.analyze.ti.ladder)") from exc
    return {"G": G, "T_nodes": Tn, "H_nodes": Hn, "notes": notes, "anchor": fl}


def _h0(phase: PhaseDir) -> float:
    return float((phase.energy() or {})["enthalpy_eV_per_atom"])


def f_vib_ti(phase, T) -> np.ndarray:
    """G_TI(T) - H0 (classical), so that H0 + contribution = G (like the quasi-harmonic model)."""
    phase = PhaseDir.of(phase)
    try:
        return ti_gibbs(phase, T)["G"] - _h0(phase)
    except MissingData as exc:
        from heatup.analyze.thermo import MissingData as ThermoMissing
        raise ThermoMissing(str(exc)) from exc


def f_vib_ti_quantum(phase, T) -> np.ndarray:
    """``TI`` plus the harmonic quantum correction F_Q - F_cl (zero-point energy, Bose-Einstein statistics)."""
    from heatup.analyze.thermo import MissingData as ThermoMissing, load_harmonic
    phase = PhaseDir.of(phase)
    ha = load_harmonic(phase)
    if not ha:
        raise ThermoMissing(f"{phase.tag}: TI_quantum needs harmonic/harmonic.json")
    om, w = ha["modes"].physical()
    T = np.atleast_1d(np.asarray(T, float))
    corr = np.asarray(ha["modes"].f_vib(T), float) - classical_harmonic(om, w, T)
    return f_vib_ti(phase, T) + corr


def flags(phase, T, model: str = "ti") -> list[str]:
    """Quality flags of the TI free energy of *phase* (shown by ``thermo.free_energy``)."""
    phase = PhaseDir.of(phase)
    fl = load_frenkel_ladd(phase) or {}
    out = list(fl.get("flags", []))
    try:
        Tn, Hn, notes = enthalpy_points(phase)
    except Exception as exc:  # noqa: BLE001
        return out + [f"TI: H(T) unavailable ({exc})"]
    out += [f"TI: {n}" for n in notes]
    if len(Tn) > 1:
        out += heat_capacity_flags(Tn, Hn, cfg.ti.cp_jump_factor)
        gaps = np.diff(Tn[Tn > 0])
        if gaps.size and gaps.max() > 250:
            out.append(f"TI: H(T) nodes up to {gaps.max():g} K apart: add MD temperatures (ti.ladder)")
    if cfg.ti.quantum_warning_K and np.min(T) < cfg.ti.quantum_warning_K and str(model).lower() == "ti":
        out.append(f"TI is classical: below ~{cfg.ti.quantum_warning_K:g} K zero-point energy matters (model TI_quantum)")
    return out
