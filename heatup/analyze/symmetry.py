"""heatup.analyze.symmetry
=========================
Space group of a crystal AFTER its NPT run, so that phases can be compared on the hull by what they are at T, not by what they were at 0 K.

The time-averaged structure (positions and cell of the production part) is never exactly symmetric: every mean position carries the thermal
noise of a finite run.  One fixed tolerance either finds P1 everywhere or invents symmetry.  Here

1. species without a mean site (diffusing ions, ligands of groups that turn) are left out: the result is then the space group of the FRAMEWORK,
   and ``atoms`` says of which species;
2. the noise is measured: rms change of the mean positions between the two halves of the run;
3. candidate groups come from moyopy at several tolerances, plus the group of the starting structure; the most symmetric one whose operations
   map the mean structure onto itself within ``2.5 x noise + 0.03 A`` (rms, worst operation) is taken;
4. the relaxed starting structure is judged with the SAME limit (``start_same_limit``): some relaxed structures are a distorted version of a
   more symmetric one by less than the noise.  ``changed`` compares these two, so a loose limit alone is never reported as a transition.

On 272 runs (20 ps, 300-1200 K) that kept their framework the two halves of a run give the same group in 93 % of the cases.
"""
from __future__ import annotations

import numpy as np

TOLERANCES_A = (0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6)       # moyopy, only to propose candidates
NOISE_FACTOR, FLOOR_A = 2.5, 0.03
UNSURE_A = 0.25                                                             # a limit above this cannot tell small distortions apart
DRIFT_A, SPREAD_A = 0.5, 1.0                                                # a species has no mean site beyond these
MAX_OPS, MAX_FRAMES = 96, 400
TOL_PER_LIMIT = 3.0                                                         # tolerances above this x limit propose nothing that would pass


def _dataset(cell, x, numbers, tol):
    """Space group and operations that a structure has within *tol*, or None.

    moyopy, not spglib: in the mean structure of a run that transformed halfway, spglib finds hundreds of translations that almost hold but
    form no group, and repeats its search for the primitive cell for minutes to hours (800 Ti atoms that crystallised: 7 min, then P-1
    instead of P6_3/mmc).  Operations that do not fit the supercell are not returned, so ``mismatch`` cannot test them."""
    import logging

    import moyopy                                                           # outside the try: a missing package must not look like P1
    import spglib
    logging.getLogger("moyo").setLevel(logging.ERROR)                       # it warns about those operations at every call
    try:
        d = moyopy.MoyoDataset(moyopy.Cell(np.asarray(cell, float).tolist(), (x % 1.0).tolist(), [int(z) for z in numbers]), symprec=tol)
        return {"rotations": np.array(d.operations.rotations), "translations": np.array(d.operations.translations),
                "number": d.number, "international": spglib.get_spacegroup_type(d.hall_number).international_short}
    except Exception:  # noqa: BLE001 - moyopy gives up on some tolerances
        return None


def _get(d, key):
    return d[key] if isinstance(d, dict) else getattr(d, key)


def mismatch(x, cell, numbers, rotations, translations) -> float:
    """rms distance (A) between a structure and its image, for the worst of (at most ``MAX_OPS``) operations; inf if atoms do not pair up."""
    n = len(rotations)
    first = np.unique(np.asarray(rotations).reshape(n, 9), axis=0, return_index=True)[1]          # one of every rotation
    idx = first if len(first) >= MAX_OPS else np.union1d(first, np.linspace(0, n - 1, min(n, MAX_OPS - len(first) + 1)).astype(int))
    same = numbers[:, None] == numbers[None, :]
    worst = 0.0
    for k in idx:
        d = (x @ np.asarray(rotations[k]).T + translations[k])[:, None] - x[None]
        d -= np.round(d)
        d = d @ cell
        near = np.where(same, (d ** 2).sum(-1), np.inf).argmin(axis=1)
        if len(np.unique(near)) < len(near):
            return float("inf")
        v = d[np.arange(len(near)), near]
        v = v - v.mean(axis=0)                                              # rigid shift
        worst = max(worst, float(np.sqrt((v ** 2).sum(-1).mean())))
    return worst


def best_group(x, cell, numbers, limit: float, extra=()) -> dict:
    """Most symmetric space group that the structure has within *limit* (A, rms).  *extra*: results of ``_dataset`` to try as well."""
    best = {"symbol": "P1", "number": 1, "n_ops": 1, "mismatch_A": 0.0}
    # only the tolerances that can matter are tried
    tolerances = [t for t in TOLERANCES_A if t <= max(TOL_PER_LIMIT * limit, 0.05)]
    for d in [*(_dataset(cell, x, numbers, t) for t in tolerances), *extra]:
        if d is None or len(_get(d, "rotations")) <= best["n_ops"]:
            continue
        m = mismatch(x, cell, numbers, _get(d, "rotations"), _get(d, "translations"))
        if m <= limit:
            best = {"symbol": str(_get(d, "international")), "number": int(_get(d, "number")), "n_ops": len(_get(d, "rotations")), "mismatch_A": m}
    return best


def starting_structure(run_dir: str, frac0, cell0, numbers):
    """``(fractional positions, cell)`` of the structure a run started from.  The first frame is that structure in runs of HeatUp; older or
    adopted runs saved their first frame after some steps, when the atoms were already displaced: there the ``POSCAR`` beside the trajectory
    is used (same atoms, same order, less than 1 A away)."""
    import os
    frac0, cell0 = np.asarray(frac0, float), np.asarray(cell0, float)
    p = os.path.join(run_dir, "POSCAR")
    if not os.path.exists(p):
        return frac0, cell0
    try:
        from ase.io import read
        a = read(p)
        if len(a) != len(frac0) or not np.array_equal(a.numbers, np.asarray(numbers)):
            return frac0, cell0
        x = a.get_scaled_positions(wrap=False)
        d = frac0 - x
        d -= np.round(d)
        return (x, a.cell.array) if np.sqrt(((d @ cell0) ** 2).sum(-1).mean()) < 1.0 else (frac0, cell0)
    except Exception:  # noqa: BLE001 - an unreadable POSCAR
        return frac0, cell0


def space_group_after(frac, cell, numbers, start_frac, start_cell, mobile=()) -> dict | None:
    """Space group of the time-averaged structure.

    *frac* ``(T, N, 3)`` fractional positions of the production part (jumps across the boundary are removed here), *cell* ``(T, 3, 3)``,
    *numbers* ``(N,)`` atomic numbers, *start_frac*, *start_cell*: the relaxed structure the run started from (same atoms, same order),
    *mobile*: symbols known to have no mean site.  ``None`` if no species has one (a melt) or the run is too short.
    """
    from ase.data import chemical_symbols
    frac, cell, numbers = np.asarray(frac, float), np.asarray(cell, float), np.asarray(numbers)
    if len(frac) < 20:
        return None
    k = max(1, len(frac) // MAX_FRAMES)
    x, h = frac[::k], cell[::k]
    step = np.diff(x, axis=0)
    x = x[0] + np.concatenate([np.zeros_like(x[:1]), np.cumsum(step - np.round(step), axis=0)])
    hm, half = h.mean(0), len(x) // 2
    symbols = np.array([chemical_symbols[z] for z in numbers])
    kinds = sorted(set(symbols))

    def centred(w):
        return x - x[:, w].mean(axis=1, keepdims=True)

    keep = [s for s in kinds if s not in set(mobile)]
    for _ in range(3):                                                      # the drift is that of the framework, known once the others are out
        w = np.isin(symbols, keep)
        if not w.any():
            return None
        y = centred(w)
        drift = np.linalg.norm((y[half:].mean(0) - y[:half].mean(0)) @ hm, axis=1)
        spread = np.sqrt((((y - y.mean(0)) @ hm) ** 2).sum(-1).mean(0))
        new = [s for s in keep if np.sqrt((drift[symbols == s] ** 2).mean()) < DRIFT_A and np.sqrt((spread[symbols == s] ** 2).mean()) < SPREAD_A]
        if new == keep:
            break
        keep = new
    if not keep:
        return None
    w = np.isin(symbols, keep)
    z, y = numbers[w], centred(w)[:, w]
    noise = float(np.sqrt((((y[half:].mean(0) - y[:half].mean(0)) @ hm) ** 2).sum(-1).mean()) / 2)
    limit = NOISE_FACTOR * noise + FLOOR_A
    x0 = np.asarray(start_frac, float)[w]
    mean = y.mean(0)
    shift = mean - x0
    mean = mean - (shift - np.round(shift - shift[0])).mean(0)              # origin of the starting structure: its operations stay valid
    ref = _dataset(start_cell, x0, z, 0.01)
    extra = [] if ref is None else [ref]
    after = best_group(mean, hm, z, limit, extra)
    start = best_group(x0, np.asarray(start_cell, float), z, 1e-2)
    loose = best_group(x0, np.asarray(start_cell, float), z, limit)
    return {"space_group": after["symbol"], "number": after["number"], "start": start["symbol"], "start_number": start["number"],
            "start_same_limit": loose["symbol"], "changed": after["number"] not in (loose["number"], start["number"]),
            "atoms": [str(s) for s in keep], "framework_only": len(keep) < len(kinds), "noise_A": noise, "limit_A": limit, "mismatch_A": after["mismatch_A"],
            "unsure": bool(limit > UNSURE_A), "n_ops": after["n_ops"]}


def describe(r: dict | None) -> str:
    """``R-3c (was C2/c)``, ``~F-43m`` when unsure, ``R-3m [Cr,S]`` when only the framework was judged, ``?`` without a result."""
    if not r:
        return "?"
    s = ("~" if r["unsure"] else "") + r["space_group"]
    if r["framework_only"]:
        s += f" [{','.join(r['atoms'])}]"
    return s + (f" (was {r['start']})" if r["changed"] else "")
