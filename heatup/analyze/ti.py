"""heatup.analyze.ti  --  vibrational models ``TI`` / ``TI_quantum``: free energy by thermodynamic integration
================================================================================================================
Exact CLASSICAL Gibbs energy of the interatomic potential, without a phonon picture (works with imaginary harmonic
branches and strong anharmonicity), in two pieces:

1. **anchor** (compute step ``frenkel_ladd``, :mod:`heatup.compute.ti`): absolute G at ONE temperature ``ti.T_ref``.
   NPT at T_ref -> mean cell V; NVT at V -> mean positions r0 and a harmonic reference U_E built from that same run
   (``ti.reference``, see below); then the potential U is switched into U_E and back
   (H(lambda) = (1-lambda) U + lambda U_E, Langevin BAOAB, smooth lambda(t))::

       F(T_ref, V) = F_E  -  (W_forward - W_backward) / 2          dissipation = (W_forward + W_backward) / 2
       G(T_ref)    = [F + P V] / N

   Reference: the **phonons of the MD** (:class:`PhononReference`: force constants that reproduce the forces of the run,
   one dynamical matrix per wave vector of the supercell; positive also where the static crystal has imaginary branches)
   or an **Einstein crystal** (:class:`EinsteinReference`: one spring per species, k = 3 kT / <|u|^2>).  The converged free
   energy is the same; the closer reference dissipates less and scatters less for the same ``ti.switch_steps``.  Both bind
   every atom to its site, so neither can be used where atoms hop.  Default: the phonons, always (:func:`choose_reference`).

   Both act on displacements relative to the centre of mass, so both
   Hamiltonians are translation invariant: no centre-of-mass singularity and no correction term.  Free energies are
   "internal" (3N - 3 degrees of freedom, centre of mass removed), the same convention as the MD (``Stationary``).

2. **temperature dependence** (no extra calculation): the NPT MD runs (step ``md``, the same runs as the diffusion
   and VDOS analysis) give H(T) = <E_pot>/N + 3/2 kT + P<V>/N, integrated with Gibbs-Helmholtz::

       G(T)/T = G(T_ref)/T_ref - int_{T_ref}^{T} H(T')/T'^2 dT'

   Finite size: both pieces are corrected to leading order in 1/N, so that they refer to 3 modes per atom like every other
   model.  H: the atoms hold 3N - 3 quadratic degrees of freedom and the fluctuating cell 6 more (``terms.md_dof``).
   G(T_ref): the 3 modes of the resting centre of mass are added back at the mean frequency of the reference.

   H(T) is piecewise linear between the data points and integrated exactly; the classical limit H(0) = H0 (relaxed
   enthalpy) is the node at 0 K, so G(0) = H0.  No extrapolation: the hull's temperatures must lie inside the data.

Which T_ref (:func:`anchor_temperatures`): the highest of ``ti.T_ref``, ``ti.T_ref_lower`` and the colder MD runs at which nothing
diffuses; the anchor tests it and goes on to the next lower one if an atom leaves its site.  Above T_ref ions may diffuse: their
entropy is in H(T).  The runs between T_ref and T must be close enough to follow H(T) through the onset (:func:`path_error`);
:func:`missing_temperatures` names the ones to add.

Validity (:func:`unreliable`: the hull then does not decide; the rest are flags): no temperature without hops (the anchor is
invalid and the phase leaves the hull with the reason); a run on the path that melted or whose framework transformed (the path
T_ref -> T must be reversible; a first-order transition is a jump of H(T)); runs too far apart.  ``TI_quantum`` adds F_Q - F_cl of the harmonic modes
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
    kind = "einstein"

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

    def free_energy(self, T: float) -> float:
        return einstein_free_energy(self.masses, self.k, T)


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


@dc.dataclass
class PhononReference:
    """Harmonic crystal with one dynamical matrix per wave vector q of the supercell:  U_E = 1/2 sum_q x_q^+ D(q) x_q / Nc,
    x = sqrt(m) (r - r0).  Atoms are ordered as ``unit.repeat(reps)`` gives them (cell by cell).  The three uniform
    translations have zero frequency, so U_E does not depend on the centre of mass."""
    r0: np.ndarray            # (N, 3) A
    D: np.ndarray             # (r1, r2, r3, 3 nb, 3 nb) complex, eV/(A^2 amu), Hermitian, D(-q) = D(q)*
    masses: np.ndarray        # (N,) amu
    n_raised: int = 0         # modes whose fitted frequency was replaced by its lower limit (:func:`fit_phonon_reference`)
    kind = "phonons"

    def __post_init__(self):
        self.r0 = np.asarray(self.r0, float)
        self.masses = np.asarray(self.masses, float)
        self._sq = np.sqrt(self.masses)[:, None]
        self._shape = (*self.D.shape[:3], self.D.shape[-1])

    def displacements(self, pos) -> np.ndarray:
        d = np.asarray(pos, float) - self.r0
        return d - (self.masses[:, None] * d).sum(0) / self.masses.sum()

    def energy_forces(self, pos) -> tuple[float, np.ndarray]:
        x = self.displacements(pos) * self._sq
        xq = np.fft.fftn(x.reshape(self._shape), axes=(0, 1, 2))
        y = np.fft.ifftn((self.D @ xq[..., None])[..., 0], axes=(0, 1, 2)).real.reshape(-1, 3)
        return 0.5 * float((x * y).sum()), -y * self._sq

    def frequencies_meV(self) -> np.ndarray:
        """The 3N - 3 frequencies (hbar w, meV) without the uniform translations, ascending."""
        ev = np.linalg.eigvalsh(self.D)
        gamma = np.sort(ev[0, 0, 0])
        if np.abs(gamma[:3]).max() > 1e-8 * ev.max():
            raise ValueError("phonon reference: no translational zero modes")
        rest = np.ones(ev.shape[:3], bool)
        rest[0, 0, 0] = False
        lam = np.concatenate([gamma[3:], ev[rest].ravel()])
        if lam.min() <= 0:
            raise ValueError("phonon reference: a mode has no positive frequency")
        return np.sort(1e3 * HBAR_EV_S * np.sqrt(lam * EV_PER_A2_AMU_TO_S2))

    def free_energy(self, T: float) -> float:
        """Classical free energy (eV, whole cell), 3N - 3 modes: the convention of :func:`einstein_free_energy`."""
        kT = KB_EV * T
        return kT * float(np.log(1e-3 * self.frequencies_meV() / kT).sum())


def fit_phonon_reference(pos, forces, masses_amu, reps, T: float, shrink: float = 0.1, floor: float = 0.1) -> PhononReference:
    """Force constants of the MD: per wave vector the Hermitian D(q) that minimises <|g_q + D(q) x_q|^2> over the frames
    (x = sqrt(m) u, g = f / sqrt(m); normal equations D S + S D = -(C + C^+), S = <x x^+>, C = <g x^+>).

    ``pos`` / ``forces``: (frames, N, 3), unwrapped, centre of mass removed, constant cell, atoms ordered as
    ``unit.repeat(reps)``.  In the canonical ensemble <g x^+> = -kT, so D -> kT S^-1: positive however anharmonic the
    potential.  Two safeguards for short runs: *shrink* adds the Einstein crystal of the same run with this relative weight
    (it decides only directions the run has hardly sampled), and an eigenvalue that is still below *floor* x kT / <|x|^2> of
    its mode is raised to that (counted in ``n_raised``).  The equilibrium positions are those where the fitted forces
    vanish, moved from the mean positions by no more than the rms amplitude of each mode.  Raises ``ValueError`` with fewer
    frames than needed."""
    pos, forces, m = np.asarray(pos, float), np.asarray(forces, float), np.asarray(masses_amu, float)
    reps = tuple(int(r) for r in reps)
    nc = int(np.prod(reps))
    ns, n = pos.shape[:2]
    if n % nc:
        raise ValueError(f"{n} atoms are not {nc} copies of one cell")
    nb = n // nc
    if not np.allclose(m, np.tile(m[:nb], nc)):
        raise ValueError("atoms are not ordered cell by cell")
    d = 3 * nb
    if ns < 2 * d:
        raise ValueError(f"{ns} frames for {d} modes per wave vector: at least {2 * d} are needed")
    r0 = pos.mean(0)
    sq = np.sqrt(m)[None, :, None]

    def to_q(a):                                               # -> (nq, frames, 3 nb)
        return np.moveaxis(np.fft.fftn(a.reshape(ns, *reps, d), axes=(1, 2, 3)).reshape(ns, nc, d), 0, 1)

    u = pos - r0
    g0 = forces.mean(0)
    x = to_q(u * sq)
    g = to_q((forces - g0) / sq)
    S = np.swapaxes(x, 1, 2) @ x.conj() / (ns * nc)
    C = np.swapaxes(g, 1, 2) @ x.conj() / (ns * nc)
    del x, g
    kT = KB_EV * T
    if shrink:
        msd = (u ** 2).sum(-1).mean(0).reshape(nc, nb).mean(0)                # per atom of the cell
        s0 = shrink * np.repeat(m[:nb] * msd / 3.0, 3)                         # = shrink * kT / (Einstein eigenvalue)
        S = S + np.diag(s0)
        C = C - np.eye(d) * shrink * kT
    s, V = np.linalg.eigh(S)
    Vh = np.conj(np.swapaxes(V, 1, 2))
    rhs = -(Vh @ (C + np.conj(np.swapaxes(C, 1, 2))) @ V)
    den = s[:, :, None] + s[:, None, :]
    ok = den > 1e-10 * s.max()
    D = V @ np.where(ok, rhs / np.where(ok, den, 1.0), 0.0) @ Vh

    e = np.zeros((d, 3))                                       # uniform translations at q = 0
    for a in range(3):
        e[a::3, a] = np.sqrt(m[:nb])
    e /= np.linalg.norm(e, axis=0)
    P = np.eye(d) - e @ e.T
    D[0] = P @ D[0] @ P

    lam, W = np.linalg.eigh(0.5 * (D + np.conj(np.swapaxes(D, 1, 2))))
    var = np.einsum("qia,qij,qja->qa", W.conj(), S, W, optimize=True).real
    low = np.where(var > 1e-10 * var.max(), floor * kT / np.maximum(var, 1e-300), 0.0)
    acoustic = np.zeros_like(lam, bool)
    acoustic[0] = np.einsum("ia,ib->a", np.abs(e.T @ W[0]) ** 2, np.ones((3, 1))) > 0.5
    raised = (lam < low) & ~acoustic
    lam = np.where(acoustic, 0.0, np.where(raised, low, lam))
    D = ((W * lam[:, None, :]) @ np.conj(np.swapaxes(W, 1, 2))).reshape(*reps, d, d)
    minus = np.roll(np.flip(D, axis=(0, 1, 2)), 1, axis=(0, 1, 2)).conj()      # D(-q)* = D(q): real force constants
    ref = PhononReference(r0, 0.5 * (D + minus), m, n_raised=int(raised.sum()))

    lam, W = np.linalg.eigh(ref.D.reshape(nc, d, d))
    a = np.einsum("qia,qi->qa", W.conj(), to_q(np.broadcast_to(g0[None] / sq, (ns, n, 3)))[:, 0] / nc ** 0.5)      # mean force per mode
    shift = np.where(lam > 1e-9 * lam.max(), a / np.where(lam > 1e-9 * lam.max(), lam, 1.0), 0.0)
    amp = np.sqrt(kT / np.where(lam > 1e-9 * lam.max(), lam, np.inf))
    shift = shift * np.minimum(1.0, amp / np.maximum(np.abs(shift), 1e-300))
    dx = np.fft.ifftn((W @ shift[..., None])[..., 0].reshape(*reps, d) * nc ** 0.5, axes=(0, 1, 2)).real.reshape(n, 3) / sq[0]
    ref.r0 = r0 + dx - (m[:, None] * dx).sum(0) / m.sum()
    return ref


def fit_einstein_reference(pos, masses_amu, symbols, T: float) -> EinsteinReference:
    """One spring constant per species from the mean-square displacement of the frames, k = 3 kT / <|u|^2>."""
    pos, sym = np.asarray(pos, float), np.asarray(symbols)
    r0 = pos.mean(0)
    msd = ((pos - r0) ** 2).sum(-1).mean(0)
    k = np.empty(len(sym))
    for s in set(sym.tolist()):
        k[sym == s] = 3.0 * KB_EV * T / msd[sym == s].mean()
    return EinsteinReference(r0, k, masses_amu)


REFERENCES = ("phonons", "einstein", "auto")


def sampling(steps: int, stride: int, n_cell: int) -> tuple[int, int]:
    """``(steps, stride)`` of the production half of the NVT run so that the phonons of a cell of *n_cell* atoms can be fitted
    (6 frames per atom, :func:`fit_phonon_reference`) and, where the run allows it, also from half of the frames (12), which is what
    their quality is measured with.  Only ever samples more, never less, than asked."""
    need = 6 * int(n_cell)
    stride = max(1, min(int(stride), int(steps) // (2 * need)))
    return max(int(steps), 2 * need if stride == 1 and steps < 2 * need else 0), stride


def choose_reference(pos, forces, epot, masses_amu, symbols, reps, T: float, kind: str = "phonons"):
    """``(reference, info)`` of the anchor from the frames of its NVT run.

    ``phonons`` (default): always the phonons; ``ValueError`` if they cannot be built, never another reference in silence.
    ``einstein``: always the Einstein crystal.
    ``auto``: both are built from the first half of the frames and tried on the second half; the one with the smaller standard
    deviation of U - U_E (what makes the switching dissipate) is taken and rebuilt from all frames; the Einstein crystal if the
    phonons cannot be built.
    ``info`` holds both standard deviations whatever the choice (``None``: not enough frames to build the phonons from half)."""
    if kind not in REFERENCES:
        raise ValueError(f"ti.reference = {kind!r}: choose from {REFERENCES}")
    pos, forces, epot = np.asarray(pos, float), np.asarray(forces, float), np.asarray(epot, float)
    h, kT = len(pos) // 2, KB_EV * T

    def spread(ref):
        return float(np.std([u - ref.energy_forces(p)[0] for u, p in zip(epot[h:], pos[h:])]) / kT)

    einstein = fit_einstein_reference(pos, masses_amu, symbols, T)
    info = {"requested": kind, "sd_einstein_kT": spread(fit_einstein_reference(pos[:h], masses_amu, symbols, T)),
            "sd_phonons_kT": None, "n_modes_raised": 0, "note": ""}
    ref = einstein
    if kind == "phonons":
        try:
            ref = fit_phonon_reference(pos, forces, masses_amu, reps, T)
            ref.frequencies_meV()                              # positive, with three translations - or no reference
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"no phonon reference: {exc} (more ti.equil_steps, or ti.reference = 'einstein')") from exc
        info["n_modes_raised"] = ref.n_raised
        try:
            info["sd_phonons_kT"] = spread(fit_phonon_reference(pos[:h], forces[:h], masses_amu, reps, T))
        except (ValueError, np.linalg.LinAlgError) as exc:
            info["note"] = f"quality of the phonons not measured on unseen frames: {exc}"
    elif kind == "auto":
        try:
            info["sd_phonons_kT"] = spread(fit_phonon_reference(pos[:h], forces[:h], masses_amu, reps, T))
            phonons = fit_phonon_reference(pos, forces, masses_amu, reps, T)
            phonons.frequencies_meV()                          # positive, with three translations - or no reference
            info["n_modes_raised"] = phonons.n_raised
            if info["sd_phonons_kT"] < info["sd_einstein_kT"]:
                ref = phonons
            else:
                info["note"] = "the phonons were not closer to the potential than the Einstein crystal"
        except (ValueError, np.linalg.LinAlgError) as exc:
            info["note"] = f"no phonon reference: {exc}"
    info["used"] = ref.kind
    return ref, info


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


def segment_error(T1: float, ex1: float, T2: float, ex2: float, T: float) -> float:
    """Largest error of G(T) from joining H(T1) and H(T2) with a straight line: the part *ex* beyond the 3 kT of a harmonic crystal may rise
    anywhere between the two (a superionic transition is a step)."""
    return 0.5 * abs(ex2 - ex1) * T * (1.0 / T1 - 1.0 / T2)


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
        pts[0.0] = float(e["enthalpy_eV_per_atom"]) + min(0.0, float(fl.get("minimum_below_relaxed_eV_per_atom") or 0.0))      # the minimum it settled in
    if fl.get("H_ref_eV_per_atom") is not None:
        n = int(fl.get("H_n_atoms") or fl["n_atoms"])            # of the run behind <E_pot>: the anchor's NPT or md/<T_ref>K
        pts[float(fl["T_ref_K"])] = enthalpy(n * fl["Epot_mean_eV_per_atom"], n * fl["V_A3_per_atom"], n, float(fl["T_ref_K"]),
                                             1 if cfg.ti.hydrostatic and fl.get("H_from", "npt") == "npt" else 6)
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
        if not (fl.get("annealed") and float(t) == float(fl["T_ref_K"])):
            pts[float(t)] = h                     # an MD run at T_ref replaces the anchor's shorter average, unless it is of another minimum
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
    F_E = float(fl["F_reference_eV_per_atom"] if "F_reference_eV_per_atom" in fl else fl["F_einstein_eV_per_atom"])   # (older anchors)
    G_ref = float(fl["G_ref_eV_per_atom"]) + F_E / (int(fl["n_atoms"]) - 1)                                # 3N - 3 -> 3N modes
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


# =================================================================================================================
# which runs: the anchor's temperature, and the path from it
# =================================================================================================================

def _moving(phase: PhaseDir, t: float) -> tuple[list[str], list[str], list[str]]:
    """``(species that diffuse, those that diffuse or have started to hop, all)`` in the MD run at *t*."""
    from heatup.analyze.trajectory import run_mdstats
    d = (run_mdstats(phase, float(t)) or {}).get("diffusion") or {}
    far = [s for s, v in d.items() if v.get("mobile")]
    return far, [s for s, v in d.items() if v.get("mobile") or (v.get("msd_end_A2") or 0.0) > 0.25 * cfg.analysis.msd_mobile_A2], list(d)


def anchor_temperatures(phase) -> tuple[list[float], dict[float, str]]:
    """``(temperatures to try, highest first; {temperature: why it is not tried})``.  Candidates: ``ti.T_ref``, ``ti.T_ref_lower`` and the
    MD runs below ``ti.T_ref``.  What diffuses, hops or turns in a run does so at every higher temperature: those are not tried."""
    from heatup.core import ledger
    phase = PhaseDir.of(phase)
    top = float(cfg.ti.T_ref)
    lower = [float(t) for t in cfg.ti.T_ref_lower if 0 < float(t) < top]
    runs = {}
    for t in ledger.md_temperatures(phase):
        try:
            runs[float(t)] = _moving(phase, t)[1]                    # a few hops are enough to spoil an anchor
        except Exception as exc:  # noqa: BLE001 - an unreadable run says nothing
            log.warning("%s: md/%gK not used to choose the anchor: %s", phase.tag, t, exc)
    if lower:
        lower += [t for t, moving in runs.items() if min(lower) < t < top and not moving]
    all_t = sorted({top, *lower}, reverse=True)
    hot = {t: m for t, m in runs.items() if m}
    if not lower or not hot:
        return all_t, {}
    first = min(hot)
    keep = [t for t in all_t if t < first] or [all_t[-1]]
    return keep, {t: f"{', '.join(hot[first])} already moves in md/{first:g}K" for t in all_t if t not in keep}


def hot_runs(phase) -> list[float]:
    """MD temperatures of the phase at which some species diffuses, hops or turns."""
    from heatup.core import ledger
    phase = PhaseDir.of(phase)
    out = []
    for t in ledger.md_temperatures(phase):
        try:
            if _moving(phase, t)[1]:
                out.append(float(t))
        except Exception:  # noqa: BLE001, S112 - an unreadable run says nothing
            continue
    return out


def untried_temperatures(phase) -> list[float]:
    """Lower temperatures that an INVALID anchor on disk has not been tried at ([] for a valid one); all of them if it was never annealed."""
    fl = load_frenkel_ladd(phase)
    if not fl or fl.get("valid", False):
        return []
    if cfg.ti.anneal_steps and not fl.get("annealed"):
        return anchor_temperatures(phase)[0]
    tried = {float(x["T_K"]) for x in fl.get("tried", [])} | {float(fl.get("T_ref_K", 0.0))}
    return [t for t in anchor_temperatures(phase)[0] if t not in tried]


def _path(phase, T: float) -> tuple[float, np.ndarray, np.ndarray] | None:
    """``(T_ref, T, H - 3 kT)`` of the points G(T) is integrated over, from the anchor to the first one at or beyond *T*."""
    fl = load_frenkel_ladd(phase)
    if not fl or not fl.get("valid", False):
        return None
    Tn, Hn, _ = enthalpy_points(phase)
    T0 = float(fl["T_ref_K"])
    if T >= T0:
        above = Tn[Tn >= T - 1.0]
        w = (Tn >= T0) & (Tn <= (above.min() if above.size else Tn.max()))
    else:
        below = Tn[Tn <= T + 1.0]
        w = (Tn <= T0) & (Tn >= (below.max() if below.size else Tn.min()))
    return T0, Tn[w], (Hn - 3.0 * KB_EV * Tn)[w]


def path_error(phase, T: float) -> list[tuple[float, float, float]]:
    """``[(T1, T2, error in eV/atom at T)]`` for every interval between the runs from the anchor to *T* (:func:`segment_error`)."""
    p = _path(phase, T)
    if p is None or T <= 0:
        return []
    T0, t, ex = p
    lo, hi = min(T, T0), max(T, T0)                            # only the part of an interval that is really integrated
    return [(float(a), float(b), segment_error(max(a, lo), x, min(b, hi), y, T)) for a, b, x, y in zip(t[:-1], t[1:], ex[:-1], ex[1:])
            if min(b, hi) > max(a, lo)]


def missing_temperatures(phase, T: float, min_gap: float = 50.0) -> list[float]:
    """MD temperatures to add for *T*: *T* itself if the runs end below it, else the middle of the intervals that make the integration
    uncertain by more than ``ti.max_path_error_eV`` in all.  [] when nothing is missing or the anchor is not there."""
    p = _path(phase, T)
    if p is None:
        return []
    if p[1].max() < T - 1.0:
        return [float(T)]
    seg = sorted(path_error(phase, T), key=lambda x: -x[2])
    left, out = sum(e for *_, e in seg), []
    for a, b, e in seg:
        if left <= cfg.ti.max_path_error_eV:
            break
        if b - a >= 2 * min_gap and a > 0 and e > 0.1 * cfg.ti.max_path_error_eV:
            out.append(float(10 * round(0.05 * (a + b))))
            left -= 0.5 * e
    return sorted(out)


def unreliable(phase, T: float) -> list[str]:
    """Why the TI free energy of *phase* at *T* must not decide anything ([] = it may).  Diffusing ions are no reason: their entropy is in
    H(T); a melt, a transformed framework and a path that was not followed closely enough are."""
    from heatup.analyze.hts import _framework_transformed
    from heatup.analyze.trajectory import run_transition
    from heatup.core import ledger
    phase = PhaseDir.of(phase)
    p = _path(phase, T)
    if p is None:
        return ["no valid TI anchor"]
    out: list[str] = []
    runs = set(ledger.md_temperatures(phase))
    for t in p[1]:
        if int(round(t)) not in runs or T < p[0]:
            continue
        far, moving, species = _moving(phase, t)
        if species and len(far) == len(species):
            out.append(f"every species diffuses at {t:g} K: molten or decomposed, no longer this crystal")
            break
        moved = _framework_transformed(run_transition(phase, float(t)), moving)
        if moved and t > p[0]:
            out.append(f"the framework transformed at {t:g} K ({'; '.join(moved)}), on the way from the anchor at {p[0]:g} K: "
                       "G is right only if that is reversible")
            break
    err = path_error(phase, T)
    if sum(e for *_, e in err) > cfg.ti.max_path_error_eV:
        a, b, e = max(err, key=lambda x: x[2])
        out.append(f"the MD runs between {a:g} and {b:g} K are too far apart to integrate H(T) (+-{1e3 * sum(x[2] for x in err):.0f} meV/atom): add one in between")
    return out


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
