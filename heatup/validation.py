"""heatup.validation  --  the free energies of ``H-TS`` and ``TI`` against measured ones (notebook 04)
====================================================================================================
What is compared: ``G(T) - H(298.15 K)``, the number thermochemical tables give (as ``-[G - H(Tr)]/T``).  It contains the
absolute entropy and needs no common zero of energy between experiment and potential: nothing is fitted or shifted.

Two different errors, kept apart in every table:

* **method**: H-TS minus TI.  Both use the same potential and the same MD runs, and TI assumes nothing about the entropy, so
  the difference is the error of the H-TS entropy (plus noise);
* **potential**: TI minus experiment.  The free energy of the potential is exact there, so what is left is the potential
  (frequencies too soft or too stiff) and effects no potential has (electronic entropy, vacancies near melting).

Both models are classical MD + the quantum correction ``F_Q - F_cl`` of the MD spectrum at the same temperature (the same for
both, so it never shows up in the method error).  ``H(298.15 K)`` comes from the MD run closest to it, with the same correction.

Second test, sensitive to energies as well: the monoclinic -> tetragonal transition of HfO2 (:func:`transition`).

References
    MgO   NIST-JANAF table Mg-008, crystal (0.1 MPa), https://janaf.nist.gov/tables/Mg-008.html
    Cu    NIST-JANAF table Cu-002, crystal (0.1 MPa), https://janaf.nist.gov/tables/Cu-002.html
    HfO2  (no JANAF table) monoclinic: Cp = 17.39 + 2.08e-3 T - 3.48e5 / T^2 cal/(mol K), 298-1800 K, from the heat contents of
          Orr (1953) as quoted in DTIC AD0425887; S(298.15 K) = 59.33 (Todd 1953) and 56.15 +- 0.57 J/(mol K) (Zhou et al.,
          J. Chem. Thermodyn. 43, 970 (2011)).  The two disagree: both are kept, as the range of the reference.
          Transition: 2073 +- 10 K, 8.4 +- 0.7 kJ/mol (Luo et al., Phys. Rev. B 80, 134119 (2009)).
"""
from __future__ import annotations

import dataclasses as dc
import logging
from typing import Callable

import numpy as np
from ase import Atoms
from ase.build import bulk

from heatup.core import ledger
from heatup.core.config import KB_EV, KB_MEV, MODES_PER_ATOM, cfg, override
from heatup.core.layout import PhaseDir

log = logging.getLogger("heatup")

T_R = 298.15                                   # K, reference temperature of the tables
KJ_MOL = 10.364269656                          # meV per formula unit in 1 kJ/mol
CAL = 4.184


# =================================================================================================================
# measured data
# =================================================================================================================

@dc.dataclass(frozen=True)
class Reference:
    """``gef(T)`` = -[G(T) - H(298.15)]/T in J/(mol K): central value and range."""
    atoms_per_formula: int
    S298: float
    gef: Callable                                # T -> (value, low, high)
    T_max: float
    source: str

    def dG(self, T) -> np.ndarray:
        """``(3, len(T))``: G(T) - H(298.15 K) in meV/atom, central / lowest / highest."""
        T = np.atleast_1d(np.asarray(T, float))
        v = np.array([-T * np.asarray(g, float) * 1e-3 * KJ_MOL / self.atoms_per_formula for g in self.gef(T)])
        v[:, (T < T_R - 5) | (T > self.T_max + 1)] = np.nan                         # no extrapolation of measurements
        return np.vstack([v[0], v[1:].min(0), v[1:].max(0)])


def _table(T, gef):
    """Interpolation of a table: T * gef is smooth (its slope is the entropy), so a cubic spline through the rows is exact enough."""
    from scipy.interpolate import CubicSpline
    s = CubicSpline(np.asarray(T, float), np.asarray(T, float) * np.asarray(gef, float))
    return lambda t: (s(t) / t,) * 3


def _from_heat_capacity(a, b, c, entropies):
    """gef(T) from Cp = a + b T + c / T^2 (J/mol K) and S(298.15): the mean of *entropies* is central, all of them the range."""
    def gef(t):
        dH = a * (t - T_R) + b / 2 * (t ** 2 - T_R ** 2) - c * (1 / t - 1 / T_R)
        dS = a * np.log(t / T_R) + b * (t - T_R) - c / 2 * (1 / t ** 2 - 1 / T_R ** 2)
        v = [s + dS - dH / t for s in entropies]
        return np.mean(v, axis=0), np.min(v, axis=0), np.max(v, axis=0)
    return gef


REFERENCES: dict[str, Reference] = {
    "MgO": Reference(2, 26.924, _table(
        [298.15, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000],
        [26.924, 26.925, 28.460, 31.513, 35.072, 38.746, 42.374, 45.888, 49.262, 52.488, 55.569, 58.512, 61.325, 64.017, 66.596,
         69.071, 71.449, 73.737, 75.942]), 2000.0, "NIST-JANAF Mg-008"),
    "Cu": Reference(1, 33.164, _table(
        [298.15, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1358],
        [33.164, 33.164, 34.136, 35.997, 38.107, 40.247, 42.336, 44.343, 46.261, 48.091, 49.840, 51.516, 52.459]),
        1358.0, "NIST-JANAF Cu-002"),
    "HfO2": Reference(3, 0.5 * (59.33 + 56.15), _from_heat_capacity(17.39 * CAL, 2.08e-3 * CAL, -3.48e5 * CAL, (59.33, 56.15)),
                      1800.0, "Orr 1953 (Cp); Todd 1953 and Zhou 2011 (S)"),
}

#: first-order transitions: low-T phase, high-T phase, temperature (K) and enthalpy (kJ/mol) with their uncertainties
TRANSITIONS = {"HfO2": {"low": "monoclinic", "high": "tetragonal", "T": 2073.0, "dT": 10.0, "dH": 8.4, "ddH": 0.7,
                        "source": "Luo et al., PRB 80, 134119 (2009)"}}


# =================================================================================================================
# structures (experimental; relaxed with the potential before anything else)
# =================================================================================================================

def mgo() -> Atoms:
    return bulk("MgO", "rocksalt", a=4.212, cubic=True)


def cu() -> Atoms:
    return bulk("Cu", "fcc", a=3.615, cubic=True)


def hfo2_monoclinic() -> Atoms:
    """Baddeleyite structure, P2_1/c, 12 atoms."""
    from ase.spacegroup import crystal
    return crystal(["Hf", "O", "O"], [(0.276, 0.040, 0.208), (0.074, 0.332, 0.345), (0.449, 0.758, 0.480)],
                   spacegroup=14, cellpar=[5.1156, 5.1722, 5.2948, 90, 99.18, 90])


def hfo2_tetragonal() -> Atoms:
    """Distorted fluorite, P4_2/nmc, 6 atoms: oxygen columns shifted up and down along c."""
    a, c, d = 5.15 / np.sqrt(2), 5.29, 0.05
    return Atoms("Hf2O4", cell=[a, a, c], pbc=True, scaled_positions=[
        (0, 0, 0), (0.5, 0.5, 0.5), (0, 0.5, 0.25 + d), (0, 0.5, 0.75 + d), (0.5, 0, 0.25 - d), (0.5, 0, 0.75 - d)])


@dc.dataclass(frozen=True)
class Case:
    """One phase to compute.  ``T_ref``: anchor of the thermodynamic integration (no atom may hop there), also the lowest MD
    temperature; ``reference``: key of :data:`REFERENCES` or None (then only used in a transition)."""
    material: str
    label: str
    build: Callable[[], Atoms]
    T_ref: float
    temperatures: tuple
    reference: str | None


CASES: dict[str, Case] = {c.material + "/" + c.label: c for c in (
    Case("MgO", "rocksalt", mgo, 300.0, (300, 500, 750, 1000, 1250, 1500, 1750, 2000), "MgO"),
    Case("HfO2", "monoclinic", hfo2_monoclinic, 300.0, (300, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250), "HfO2"),
    # metastable and soft at low T: anchored where it holds
    Case("HfO2", "tetragonal", hfo2_tetragonal, 1500.0, (1500, 1750, 2000, 2250), None),
    Case("Cu", "fcc", cu, 300.0, (300, 500, 700, 900), "Cu"),
)}


# =================================================================================================================
# compute
# =================================================================================================================

def prepare(names, temperatures: dict | None = None) -> list[PhaseDir]:
    """Write the structures and plans (relaxation, MD at every temperature, anchor) of the cases *names* into
    ``cfg.phases.database_root``.  ``temperatures``: ``{name: [K, ...]}`` instead of the case's own.  Run with ``run_plan``."""
    from heatup.prepare.phases import write_phase
    from heatup.prepare.plan import prepare_phase
    out = []
    for name in names:
        c = CASES[name]
        T = sorted(float(t) for t in (temperatures or {}).get(name, c.temperatures))
        if T[0] > c.T_ref:
            T = [c.T_ref] + T
        p = write_phase(cfg.phases.database_root, c.material, c.label, c.build())
        with override(**{"ti.T_ref": c.T_ref, "terms.vibrational": "TI"}):
            prepare_phase(p, "target", steps=["relax", "md", "frenkel_ladd"], operating_T=T[-1], md_temperatures=T,
                          gates=["relax", "thermodynamic"])
        out.append(p)
    return out


def cost(names, temperatures: dict | None = None) -> list[dict]:
    """Steps and atoms of every case with the current settings (before anything runs)."""
    from heatup.core.config import AUTO_MIN_LENGTH_A
    from heatup.core.layout import resolve_supercell, upper_triangular
    rows = []
    t = cfg.ti
    for name in names:
        c = CASES[name]
        a = upper_triangular(c.build())
        n = {k: len(a) * int(np.prod(resolve_supercell(a.cell.array, len(a), supercell=s.supercell, min_length=s.min_cell_A,
                                                       max_atoms=s.max_atoms, auto_min_length=AUTO_MIN_LENGTH_A["md"], what=k)))
             for k, s in (("md", cfg.md), ("ti", cfg.ti))}
        runs = len((temperatures or {}).get(name, c.temperatures))
        rows.append({"phase": name, "MD runs": runs, "MD steps": runs * cfg.md.n_steps, "MD atoms": n["md"],
                     "anchor steps": t.npt_steps + t.equil_steps + t.n_repeats * (t.switch_equil_steps + 2 * t.switch_steps),
                     "anchor atoms": n["ti"]})
    return rows


# =================================================================================================================
# results
# =================================================================================================================

def _quantum_enthalpy(om, w, T) -> tuple[float, float]:
    """(E_Q - E_cl, Cv_Q) of the spectrum, eV/atom and eV/K/atom."""
    from heatup.analyze.thermo import cv_kernel, energy_kernel
    return (1e-3 * float((w * (energy_kernel(om, T) - KB_MEV * T)).sum()), 1e-3 * float((w * cv_kernel(om, T)).sum()))


def _noise(phase: PhaseDir, T: float, n_atoms: int, blocks: int = 5) -> float:
    """Standard error of <E_pot> per atom (eV) from block averages of the production run."""
    from heatup.analyze.trajectory import run_mdstats
    s = run_mdstats(phase, T)["series"]
    e, t = np.asarray(s["Epot_eV"], float), np.asarray(s["t_ps"], float)
    e = e[t >= t[-1] - run_mdstats(phase, T)["thermo"]["production_ps"]]
    m = np.array([b.mean() for b in np.array_split(e, blocks)])
    return float(m.std(ddof=1) / np.sqrt(blocks) / n_atoms)


def free_energies(phase) -> dict:
    """G(T) of both models at the MD temperatures (eV/atom, quantum-corrected), and ``H298``::

        {"T", "G_HTS", "G_TI", "S_HTS", "S_TI" (J/mol-atom/K), "noise", "H298" or None, "unreliable": {T: [...]}, "TI_problem": str or None}
    """
    from heatup.analyze import hts, ti
    phase = PhaseDir.of(phase)
    pts = hts.points(phase)
    T = np.array([p["T"] for p in pts])
    q = np.array([p["quantum"] for p in pts])
    dH, cv = np.array([_quantum_enthalpy(p["modes"].omega, p["modes"].weight, p["T"]) for p in pts]).T
    H = np.array([p["H"] for p in pts]) + dH
    out = {"T": T, "G_HTS": np.array([p["G"] for p in pts]), "noise": np.array([_noise(phase, p["T"], p["n_atoms"]) for p in pts]),
           "unreliable": {p["T"]: hts.unreliable(phase, p["T"]) for p in pts}, "TI_problem": None, "G_TI": np.full(len(T), np.nan),
           "flags": hts.flags(phase)}
    try:
        out["G_TI"] = ti.ti_gibbs(phase, T)["G"] + q
        out["flags"] += ti.flags(phase, T, model="ti_quantum")
    except ti.MissingData as exc:
        out["TI_problem"] = str(exc)
    i = int(np.argmin(np.abs(T - T_R)))
    out["H298"] = float(H[i] + cv[i] * (T_R - T[i])) if abs(T[i] - T_R) < 25 else None
    for k in ("HTS", "TI"):
        out[f"S_{k}"] = (H - out[f"G_{k}"]) / T * 96485.33212
    return out


def compare(names) -> list[dict]:
    """One row per phase and temperature, meV/atom: measured, both models, and the two kinds of error (``pandas.DataFrame``)."""
    rows = []
    for name in names:
        c = CASES[name]
        f = free_energies(_dir(name))
        if c.reference is None or f["H298"] is None:
            continue
        ref, lo, hi = REFERENCES[c.reference].dG(f["T"])
        for i, T in enumerate(f["T"]):
            a, b = (1e3 * (f[k][i] - f["H298"]) for k in ("G_HTS", "G_TI"))
            rows.append({"phase": name, "T (K)": T, "experiment": ref[i], "exp. +-": 0.5 * (hi[i] - lo[i]), "H-TS": a, "TI": b,
                         "method error (H-TS - TI)": a - b, "potential error (TI - exp.)": b - ref[i],
                         "MD noise": 1e3 * np.hypot(f["noise"][i], f["noise"][0]), "H-TS valid": not f["unreliable"][T]})
    return rows


ERRORS = ("method error (H-TS - TI)", "potential error (TI - exp.)")


def largest_errors(rows: list[dict]):
    """Per phase, the largest error of each kind (signed, the value of largest magnitude over the temperatures) of
    :func:`compare`'s rows, meV/atom (``pandas.DataFrame``, one row per phase; ``None`` where a phase has no value)."""
    import pandas as pd
    out = {}
    for name in dict.fromkeys(r["phase"] for r in rows):
        out[name] = {}
        for k in ERRORS:
            v = np.array([r[k] for r in rows if r["phase"] == name and r.get(k) is not None], float)
            v = v[np.isfinite(v)]
            out[name][k] = float(v[np.argmax(np.abs(v))]) if v.size else None
    return pd.DataFrame.from_dict(out, orient="index", columns=list(ERRORS)).rename_axis("phase")


def entropies(names) -> list[dict]:
    """S(298 K) in J/(mol K) per formula unit: the part of the comparison that does not involve H(T)."""
    rows = []
    for name in names:
        c = CASES[name]
        f = free_energies(_dir(name))
        if c.reference is None or f["H298"] is None:
            continue
        r = REFERENCES[c.reference]
        _, lo, hi = r.gef(np.array([T_R]))
        rows.append({"phase": name, "experiment": r.S298, "exp. range": f"{lo[0]:.1f}-{hi[0]:.1f}",
                     "H-TS": f["S_HTS"][0] * r.atoms_per_formula, "TI": f["S_TI"][0] * r.atoms_per_formula, "at T (K)": f["T"][0],
                     "source": r.source})
    return rows


def transition(material: str) -> dict:
    """G(high) - G(low) in meV/atom at the common MD temperatures, for both models, and the temperature where it vanishes."""
    t = TRANSITIONS[material]
    f = {k: free_energies(_dir(f"{material}/{t[k]}")) for k in ("low", "high")}
    T = np.array(sorted(set(f["low"]["T"]) & set(f["high"]["T"])))
    n = REFERENCES[material].atoms_per_formula
    out = {"T": T, "experiment": {"T": t["T"], "dT": t["dT"], "slope": -t["dH"] * KJ_MOL / n / t["T"],      # meV/atom/K at T
                                  "dslope": t["ddH"] * KJ_MOL / n / t["T"], "source": t["source"]},
           "unreliable": {k: {x: f[k]["unreliable"][x] for x in T if f[k]["unreliable"][x]} for k in f},
           "TI_problem": {k: f[k]["TI_problem"] for k in f if f[k]["TI_problem"]}}
    for m in ("HTS", "TI"):
        g = {k: np.array([f[k][f"G_{m}"][list(f[k]["T"]).index(x)] for x in T]) for k in f}
        d = 1e3 * (g["high"] - g["low"])
        s = np.where(np.diff(np.sign(d)) != 0)[0] if np.isfinite(d).all() else []
        out[m] = d
        out[f"T_{m}"] = float(T[s[0]] - d[s[0]] * (T[s[0] + 1] - T[s[0]]) / (d[s[0] + 1] - d[s[0]])) if len(s) else None
    return out


def _dir(name: str) -> PhaseDir:
    import os
    return PhaseDir.of(os.path.join(cfg.phases.database_root, *name.split("/")))


# =================================================================================================================
# figures
# =================================================================================================================

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
STYLE = {"H-TS": dict(color="#257de0", marker="o"), "TI": dict(color="#f47230", marker="s")}        # colour AND marker


def _axes(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def plot_comparison(rows, name: str):
    """Left: G(T) - H(298 K), measured and computed.  Right: the same minus experiment.  Open marker = H-TS not valid there."""
    import matplotlib.pyplot as plt
    r = [x for x in rows if x["phase"] == name]
    if not r:
        print(name, "no result to plot")
        return None
    ref = REFERENCES[CASES[name].reference]
    T = np.array([x["T (K)"] for x in r])
    grid = np.linspace(T_R, min(ref.T_max, T.max()), 200)
    mid, lo, hi = ref.dG(grid)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    ax[0].plot(grid, mid, color=INK, lw=2, label="experiment")
    ax[1].axhline(0, color=INK, lw=2, label="experiment")
    if (hi - lo).max() > 0.5:
        for a, l, h in ((ax[0], lo, hi), (ax[1], lo - mid, hi - mid)):
            a.fill_between(grid, l, h, color=INK, alpha=0.12, lw=0, label="spread of measurements")
    for m, st in STYLE.items():
        y = np.array([x[m] for x in r])
        e = np.array([x["experiment"] for x in r])
        s = np.array([x["MD noise"] for x in r])
        ok = np.array([x["H-TS valid"] or m == "TI" for x in r])
        for a, v in ((ax[0], y), (ax[1], y - e)):
            a.plot(T, v, color=st["color"], lw=2, label=m)
            a.scatter(T, v, s=48, marker=st["marker"], facecolor=np.where(ok, st["color"], "white"), edgecolor=st["color"], lw=1.5, zorder=3)
        ax[1].errorbar(T, y - e, yerr=s, color=st["color"], lw=0, elinewidth=1, zorder=2)
    _axes(ax[0], f"{name}: free energy", "T (K)", "G(T) $-$ H(298 K)  (meV/atom)")
    _axes(ax[1], "Difference from experiment", "T (K)", "meV/atom")
    ax[0].legend(frameon=False, labelcolor=MUTED)
    return fig


def plot_transition(d: dict, material: str):
    """G(high-T phase) - G(low-T phase): the phases change places where it crosses zero."""
    import matplotlib.pyplot as plt
    t, x = TRANSITIONS[material], d["experiment"]
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    T = d["T"]
    ax.axhline(0, color=MUTED, lw=1)
    near = np.linspace(x["T"] - 300, x["T"] + 200, 50)
    ax.plot(near, x["slope"] * (near - x["T"]), color=INK, lw=2, label="experiment (from T and $\\Delta$H)")
    for m, st in STYLE.items():
        k = m.replace("-", "")
        at = d[f"T_{k}"]
        ax.plot(T, d[k], lw=2, ms=7, label=m + (f": {at:.0f} K" if at else ": no crossing"), **st)
    _axes(ax, f"{material}: {t['high']} $-$ {t['low']}", "T (K)", "$\\Delta$G  (meV/atom)")
    ax.legend(frameon=False, labelcolor=MUTED)
    return fig
