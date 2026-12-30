"""heatup.cascade  --  the thermodynamic check in stages of increasing cost
=========================================================================
::

    0K      relaxed enthalpies                    relaxations only             reject if far above the hull
    H-TS    enthalpy + phonon entropy from MD     one MD run per phase         reject if above the hull AND the model is valid
    TI      thermodynamic integration             MD ladder + one anchor       accept / reject

One model per level, the same for the target and all its competitors.  Use any subset (``levels=["TI"]``, ``["0K", "H-TS"]``);
the last level in the list gives the verdict.  Rules (:func:`decide`, thresholds in ``cfg.cascade`` and ``cfg.gates``):

* a level before the last can only **reject** or pass on.  The hull distance is a lower bound when competitors are missing, so
  a rejection stands even then; an acceptance does not;
* where a model is not valid (H-TS with hopping ions, an element without a finite-temperature free energy) the level neither
  accepts nor rejects: **such phases go on to the next level**, and after the last one they are ``inconclusive``;
* a phase that cannot be computed is ``inconclusive``, never rejected.

:func:`assess_cascade` judges one phase from what is on disk (no calculator; says which level still needs computing).
:func:`screen_cascade` computes level by level, and only for the phases that are still alive.  The other checks (mechanical,
structural transition, vibrational) are independent of this one: ``heatup.evaluate``.
"""
from __future__ import annotations

import csv
import logging
import os

import numpy as np

from heatup.core import ledger
from heatup.core.config import cfg, override
from heatup.core.layout import PhaseDir, write_json

log = logging.getLogger("heatup")

#: level -> vibrational model of the hull (``cfg.terms.vibrational``)
LEVELS = {"0K": False, "H-TS": "H-TS", "TI": "TI", "TI_quantum": "TI_quantum"}
_ORDER = {"0K": 0, "H-TS": 1, "TI": 2, "TI_quantum": 2}
_RANK = {"accept": 0, "inconclusive": 1, "reject": 2}


def check_levels(levels=None) -> list[str]:
    levels = list(cfg.cascade.levels if levels is None else levels)
    bad = [x for x in levels if x not in LEVELS]
    if bad or not levels:
        raise ValueError(f"cascade levels {levels!r}: choose from {list(LEVELS)}")
    if [_ORDER[x] for x in levels] != sorted({_ORDER[x] for x in levels}):
        raise ValueError(f"cascade levels {levels!r} must go from cheap to expensive, each kind once")
    return levels


# =================================================================================================================
# one level
# =================================================================================================================

def decide(level: str, hull: dict, last: bool) -> tuple[str, str]:
    """``(outcome, reason)`` of one level; outcome: ``accept | reject | pass | inconclusive | missing``.  Pure function.

    ``hull``: ``{"available", "e_hull_eV", "undecided": [...], "left_out": [...], "message"}``."""
    c, g = cfg.cascade, cfg.gates
    if not hull.get("available"):
        return "missing", hull.get("message", "not computed")
    e = hull["e_hull_eV"]
    d = f"{1e3 * e:+.1f} meV/atom"
    if hull.get("undecided"):
        return ("inconclusive" if last else "pass"), f"{d}, not decisive: " + "; ".join(hull["undecided"])
    limit = {"0K": c.reject_0K_eV, "H-TS": c.reject_hts_eV}.get(level, g.hull_fail_eV)
    if last:
        limit = min(limit, g.hull_fail_eV)
    if e > limit:
        return "reject", f"{d} > {1e3 * limit:.0f}"
    if not last:
        return "pass", d
    if e > g.hull_ok_eV:
        return "inconclusive", f"{d}: metastable (between {1e3 * g.hull_ok_eV:.0f} and {1e3 * limit:.0f})"
    if hull.get("left_out"):
        return "inconclusive", f"{d}, but competitors are missing from the hull: {', '.join(hull['left_out'])}"
    return "accept", d


def _hull(phase: PhaseDir, level: str, T: float, window: float | None) -> dict:
    from heatup.analyze.hull import assess_thermodynamic_stability, zero_k_hull
    if level == "0K":
        h = zero_k_hull(phase)
        e = h.get("e_hull_0K_eV")                    # a missing competitor makes it a lower bound: enough to reject, not to go on without a word
        return {**h, "e_hull_eV": e, "undecided": (h.get("undecided") or []) if e is not None and e <= cfg.cascade.reject_0K_eV else [], "left_out": []}
    grid = sorted({float(t) for t in np.linspace(0.0, T, max(2, int(T // 50) + 1))})      # TI does not extrapolate: end at T
    with override(**{"terms.vibrational": LEVELS[level], "hull.temperatures": grid}):
        h = assess_thermodynamic_stability(phase, operating_T=T, window=window, write=False)
    return {**h, "e_hull_eV": h.get("e_hull_at_T_eV")}


def assess_cascade(phase_dir, operating_T: float | None = None, levels=None) -> dict:
    """Verdict of one phase from the files on disk.  Returns (and writes to ``stability/cascade.json``)::

        {"phase", "operating_T_K", "verdict": accept | reject | inconclusive, "decided_by": level or None,
         "needs": level that must be computed first (or None), "reason", "levels": [{"level", "outcome", "reason",
         "e_hull_eV", "decomposition", "undecided", "flags"}, ...]}
    """
    phase = PhaseDir.of(phase_dir)
    levels = check_levels(levels)
    T = ledger.operating_T(phase) if operating_T is None else float(operating_T)
    rows, verdict, by, needs, reason = [], "inconclusive", None, None, ""
    for i, level in enumerate(levels):
        try:
            h = _hull(phase, level, T, cfg.cascade.competitor_window_eV)
        except Exception as exc:  # noqa: BLE001  one phase's problem is never another's
            h = {"available": False, "message": f"evaluation failed: {exc}"}
        outcome, reason = decide(level, h, last=i == len(levels) - 1)
        rows.append({"level": level, "outcome": outcome, "reason": reason, "e_hull_eV": h.get("e_hull_eV"),
                     "decomposition": h.get("decomposition") or {}, "undecided": h.get("undecided") or [],
                     "flags": h.get("flags") or []})
        if outcome == "missing":
            needs = level
            break
        if outcome != "pass":
            verdict, by = outcome, level
            break
    res = {"phase": phase.tag, "operating_T_K": T, "verdict": verdict, "decided_by": by, "needs": needs,
           "reason": f"{rows[-1]['level']}: {reason}", "levels": rows}
    os.makedirs(phase.stability_dir, exist_ok=True)
    write_json(os.path.join(phase.stability_dir, "cascade.json"), res)
    log.info("%s cascade -> %s (%s)", phase.tag, verdict.upper(), res["reason"][:200])
    return res


# =================================================================================================================
# compute level by level
# =================================================================================================================

def _prepare(phase: PhaseDir, T: float, relax: bool) -> None:
    """A plan with the relaxation of the target and of its competitors (existing plans keep everything they have)."""
    from heatup.prepare.plan import prepare_competitors, prepare_phase
    asked = (["relax"] if relax else []) + ["thermodynamic"]
    if ledger.read_plan(phase) is None:
        with override(**{"terms.vibrational": "H-TS"}):
            prepare_phase(phase, "target", steps=["relax"], operating_T=T, md_temperatures=[T], gates=asked)
    with ledger.applied(ledger.read_plan(phase)), override(**{"plan.gates": asked}):
        prepare_competitors([phase], steps=["relax"], md_temperatures=[])


def _competitors(phase: PhaseDir) -> list[PhaseDir]:
    """The competitors that matter: usable, relaxed, within ``cascade.competitor_window_eV`` of the 0 K hull."""
    from heatup.analyze.hull import prune_competitors, usable_competitors
    from heatup.prepare.phases import phase_from_dir
    comps = [p for p in usable_competitors(phase)[0] if p.phase_dir.has_relaxation()]
    return [p.phase_dir for p in prune_competitors(phase_from_dir(phase, "target"), comps, cfg.cascade.competitor_window_eV)[0]]


def _level_work(level: str, T: float, md_temperatures) -> tuple[list[str], list[float]]:
    """``(steps, MD temperatures)`` a level needs for every phase of the hull."""
    from heatup.analyze.ti import ladder
    steps = [s for s in ledger.COMPUTE_STEPS if s in ledger.THERMO_STEPS[str(LEVELS[level]).lower()]]
    if level == "H-TS":
        return steps, sorted({float(t) for t in (md_temperatures or [])} | {float(T)})
    return steps, ladder(max(T, cfg.ti.T_ref), dT=cfg.cascade.ti_step_K)


def screen_cascade(targets, operating_T: float | None = None, levels=None, md_temperatures=None, out_dir: str | None = None,
                   device: str | None = None, relax: bool = True) -> list[dict]:
    """Compute and judge *targets* (structure folders) level by level; a phase that is rejected costs nothing further.

    Everything computed is cached and shared (a competitor of several targets is computed once; a rerun continues where it
    stopped).  ``md_temperatures``: extra MD temperatures of the H-TS level; two or more switch on the Gibbs-Helmholtz check of
    the entropy.  Returns the results of :func:`assess_cascade`, best first (``<out_dir>/cascade.json`` and ``.csv``)."""
    from heatup.compute.execute import run_plan
    from heatup.prepare.phases import to_database
    from heatup.prepare.plan import extend_plan
    levels = check_levels(levels)
    phases = [PhaseDir.of(to_database(t)) for t in targets]
    temps = {p.tag: float(operating_T if operating_T is not None else ledger.operating_T(p)) for p in phases}
    for p in phases:
        _prepare(p, temps[p.tag], relax)
    run_plan(phases, device=device, steps=["relax"])

    results: dict[str, dict] = {}
    alive = list(phases)
    for i, level in enumerate(levels):
        if level != "0K":
            for p in (p for p in alive if p.has_relaxation()):
                steps, md_T = _level_work(level, temps[p.tag], md_temperatures)
                like = extend_plan(p, steps, md_T)
                comps = _competitors(p)
                for c in comps:
                    extend_plan(c, steps, md_T, like=like)
                log.info("cascade %s: %s + %d competitor(s), MD at %s K", level, p.tag, len(comps), ", ".join("%g" % t for t in md_T))
                run_plan([p, *comps], device=device, steps=steps, include_competing=False)
                if "frenkel_ladd" in steps:                          # runs that the integration of a phase still needs
                    from heatup.compute.ti import complete_ladder
                    complete_ladder([p, *comps], temps[p.tag], device=device)
        for p in alive:
            results[p.tag] = assess_cascade(p, temps[p.tag], levels)
        alive = [p for p in alive if results[p.tag]["needs"] in levels[i + 1:]]       # passed this level, waits for a later one
        log.info("cascade: %d of %d phase(s) continue after %s", len(alive), len(phases), level)
        if not alive:
            break

    rows = sorted(results.values(), key=lambda r: (_RANK[r["verdict"]], r["levels"][-1]["e_hull_eV"] if r["levels"][-1]["e_hull_eV"] is not None else 9.0))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        write_json(os.path.join(out_dir, "cascade.json"), rows)
        with open(os.path.join(out_dir, "cascade.csv"), "w", newline="") as fh:
            table = cascade_rows(rows)
            w = csv.DictWriter(fh, fieldnames=list(table[0]) if table else ["phase"])
            w.writeheader()
            w.writerows(table)
    return rows


def cascade_rows(results: list[dict]) -> list[dict]:
    """Flat table (``pandas.DataFrame``): one row per phase, the hull distance of every level in meV/atom."""
    names = [x for x in LEVELS if any(lv["level"] == x for r in results for lv in r["levels"])]
    out = []
    for r in results:
        e = {lv["level"]: lv["e_hull_eV"] for lv in r["levels"]}
        out.append({"phase": r["phase"], "T_K": r["operating_T_K"], "verdict": r["verdict"], "decided_by": r["decided_by"],
                    **{f"{n} (meV)": None if e.get(n) is None else round(1e3 * e[n], 1) for n in names},
                    "needs": r["needs"], "reason": r["reason"]})
    return out
