"""heatup.analyze.hull
======================
Thermodynamic check - temperature-dependent convex hull, from cached results only.

Workflow
--------
1. competing phases = the phases of the database whose elements are a subset of the target's, with a converged
   relaxation (put there by ``prepare_project``, computed by ``run_plan``) **and calculated with the target's
   settings**: a hull compares free energies, so a phase whose plan has other relaxation/phonon options than the
   target's is refused with a warning, never silently mixed in (:func:`usable_competitors`);
2. optional **0 K pruning**: the 0 K hull of the relaxed enthalpies; every competitor more than the
   plan's ``prune_window_eV`` above it is left out (opt-in; default: no pruning).  :func:`prune_competitors` is the *same* function notebook 2 uses to
   decide which competitors get phonons, so the two stages always agree on the competitor set;
3. G(T) for every phase with the *same* method (:mod:`heatup.analyze.thermo`): the target is **not** treated with
   a different method than its competitors (v0.2 compared an anharmonic target with harmonic competitors, which
   makes the hull distance depend on the method offset, not on chemistry);
4. hull at every temperature; the target's *signed* distance to the hull of its competitors (negative = stable
   with margin) at the phase's operating temperature;
5. optional anharmonic overlay: G(H-TS, from the target's MD) - G(selected harmonic or quasi-harmonic model) of the target is
   added to its distance (an estimate, reported next to - never instead of - the consistent number);
6. the result may be **undecided** (``res["undecided"]``, status ``warn`` whatever the distance): the model ``H-TS`` is not valid
   for the target or for a phase it decomposes into (hopping ions, ...: ``analyze.hts.unreliable``), or the decomposition rests
   on an element whose free energy is unknown.  For ``H-TS`` / ``TI`` an element without a usable free energy (molten or
   gaseous: O2, S, I2 ...) enters with its 0 K enthalpy as a placeholder - harmless unless the target decomposes into it.

7. the space group of every phase after its NPT run is stored with it (``competitors[tag]["space_group"]``) and a competitor of the same composition
   that has become the same as the target is flagged.  It never changes the distance or the status.

Not included (documented limitations): gas-phase corrections for O2/N2/F2 references, spin/orbital contributions
beyond ``magnetic/moments.json``, finite-size / charged defects.
"""

from __future__ import annotations

import logging
import os
from collections import defaultdict

import numpy as np

from heatup.analyze.thermo import free_energy, reference_energy
from heatup.core import ledger
from heatup.core.config import STATUS_FAIL, STATUS_MISSING, STATUS_OK, STATUS_WARN, cfg
from heatup.core.layout import PhaseDir, write_json
from heatup.prepare.phases import Phase, find_competing_phases, phase_from_dir, unanswered_query

log = logging.getLogger("heatup")


# ---------------------------------------------------------------------------
# hull arithmetic (pure functions - unit tested analytically)
# ---------------------------------------------------------------------------

def _entry(comp: dict, e_per_atom: float, name: str):
    from pymatgen.analysis.phase_diagram import PDEntry
    from pymatgen.core import Composition
    return PDEntry(Composition(comp), float(e_per_atom), name=name)   # fractions sum to 1 -> E per atom


def has_element_references(elements, comps) -> list[str]:
    """Elements for which no pure-element competitor exists (hull would be undefined)."""
    pure = {next(iter(c)) for c in comps if len(c) == 1}
    return sorted(set(elements) - pure)


def hull_distance(target_comp: dict, target_G: float, competitors: dict) -> dict:
    """Signed distance (eV/atom) of the target above the hull of *competitors*.

    ``competitors``: ``{name: (composition_fractions, G_per_atom)}``.
    Negative => the target lies below the competitors' hull (stable by that margin).
    """
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    missing = has_element_references(target_comp, [c for c, _ in competitors.values()])
    if missing:
        raise ValueError(f"no elemental reference for {missing}: add the pure elements to the competitors")
    entries = [_entry(c, g, n) for n, (c, g) in competitors.items()]
    pd = PhaseDiagram(entries)
    t = _entry(target_comp, target_G, "TARGET")
    decomp, e = pd.get_decomp_and_e_above_hull(t, allow_negative=True)
    return {"e_hull_eV": float(e),
            "decomposition": {k.name: float(v) for k, v in decomp.items()} if decomp else {},
            "stable_phases": sorted(x.name for x in pd.stable_entries)}


def hull_scan(target_comp: dict, target_G: np.ndarray, competitors: dict) -> dict:
    """:func:`hull_distance` at every temperature. ``competitors[name] = (comp, G(T) array)``."""
    n = len(target_G)
    e = np.zeros(n)
    dec: list[dict] = []
    stable: list[list[str]] = []
    for i in range(n):
        r = hull_distance(target_comp, float(target_G[i]),
                          {k: (c, float(g[i])) for k, (c, g) in competitors.items()})
        e[i] = r["e_hull_eV"]
        dec.append(r["decomposition"])
        stable.append(r["stable_phases"])
    return {"e_hull_eV": e, "decomposition": dec, "stable_phases": stable}


# ---------------------------------------------------------------------------
# 0 K pre-screen
# ---------------------------------------------------------------------------

def zero_k_screen(target: Phase, competitors: list[Phase]) -> dict:
    """0 K enthalpy hull of target + competitors -> distance of each competitor (>= 0)."""
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    ent = []
    ref = {}
    for p in [target] + competitors:
        h0 = reference_energy(p.phase_dir)
        if h0 is None:
            continue
        ref[p.tag] = h0
        ent.append(_entry(p.composition, h0, p.tag))
    pd = PhaseDiagram(ent)
    dist = {e.name: float(pd.get_e_above_hull(e, allow_negative=True)) for e in ent}
    return {"e_above_hull_0K": dist, "H0": ref}


def THERMO_STEPS_OF(target_dir) -> tuple:
    """The calculations whose settings must agree between target and competitor for the hull's method."""
    return ledger.gate_steps("thermodynamic", ledger.vibrational_model(target_dir), target_dir)


def usable_competitors(target_dir) -> tuple[list[Phase], dict[str, dict]]:
    """``(usable, refused)``: the database's competitors of *target_dir*, split by whether their calculation settings
    (plan options of the steps the hull uses) equal the target's.  ``refused = {tag: {option: (theirs, target's)}}``.
    Phases without a plan (results from elsewhere) are judged by what exists."""
    target_dir = PhaseDir.of(target_dir)
    tplan = ledger.read_plan(target_dir)
    comps = find_competing_phases(target_dir, local_only=True)
    if tplan is None:
        return comps, {}
    hull_steps = ["relax", *THERMO_STEPS_OF(target_dir)]
    ok, refused = [], {}
    for p in comps:
        cplan = ledger.read_plan(p.phase_dir)
        conflicts = ledger.plan_conflicts(cplan, hull_steps, tplan.options) if cplan else {}
        if conflicts:
            refused[p.tag] = conflicts
        else:
            ok.append(p)
    return ok, refused


def refusal_note(tag: str, conflicts: dict) -> str:
    what = ", ".join(f"{k}: {a} vs {b}" for k, (a, b) in list(conflicts.items())[:4])
    return (f"[reuse refused] {tag} was prepared/calculated with other settings ({what}) - not used as a competing phase; "
            "delete its folder to recompute it with the current settings")


def takes_part(target_comp: dict, refs: dict, window: float) -> set[str]:
    """Names in *refs* (``{name: (composition, H)}``) that would enter the decomposition of *target_comp* if their free energy fell by
    *window* eV/atom relative to all the others: the only competitors the hull distance of the target can depend on."""
    out = set()
    for name, (c, h) in refs.items():
        low = {**refs, name: (c, h - window)}
        if hull_distance(target_comp, 0.0, low)["decomposition"].get(name, 0.0) > 1e-6:
            out.add(name)
    return out


def prune_competitors(target: Phase, competitors: list[Phase], window: float | None, relevant_only: bool | None = None):
    """``(keep, dropped, zero_K)``: competitors within *window* eV/atom of the 0 K hull (None = keep all) and, with *relevant_only*
    (default: the plan's ``prune_irrelevant``), able to take part in the decomposition of the target (:func:`takes_part`)."""
    z = zero_k_screen(target, competitors)
    part = None
    if window is not None and (ledger.prune_irrelevant(target.phase_dir) if relevant_only is None else relevant_only):
        part = takes_part(target.composition, {p.tag: (p.composition, z["H0"][p.tag]) for p in competitors if p.tag in z["H0"]}, window)
    keep, dropped = [], []
    for p in competitors:
        d = z["e_above_hull_0K"].get(p.tag)
        (keep if d is not None and (window is None or d <= window) and (part is None or p.tag in part) else dropped).append(p)
    return keep, dropped, z


def pruned_competitors(target_dirs=None) -> dict[str, str]:
    """``{competitor tag: reason}`` for the competitors of the plan (``role == "competitor"``) that the 0 K screen
    drops for *every* target they compete with.  A competitor whose relaxation (or whose target's) is missing is
    undecided and therefore not pruned.  Used by notebook 2 (skip their phonons/MD) and the status table."""
    from heatup.core.layout import iter_phase_dirs
    targets = [PhaseDir.of(t) for t in (target_dirs if target_dirs is not None else iter_phase_dirs(cfg.phases.database_root))]
    seen: dict[str, int] = defaultdict(int)
    dropped_for: dict[str, list[str]] = defaultdict(list)
    for t in targets:
        if ledger.prune_window(t) is None:               # pruning is opt-in: nothing is ever pruned without a window
            continue
        tph = phase_from_dir(t, "target")
        if tph is None or not t.has_relaxation():
            continue
        comps = usable_competitors(t)[0]
        relaxed = [p for p in comps if p.phase_dir.has_relaxation()]
        try:
            _, dropped, z = prune_competitors(tph, relaxed, ledger.prune_window(t))
        except Exception as exc:  # noqa: BLE001
            log.debug("0 K screen for %s failed: %s", t.tag, exc)
            continue
        for p in comps:
            seen[p.tag] += 1
        for p in dropped:
            d = z["e_above_hull_0K"].get(p.tag)
            dropped_for[p.tag].append("not on the 0 K hull" if d is None else
                                        f"cannot take part in the decomposition of {t.tag}" if d <= ledger.prune_window(t) else f"{1e3 * d:.0f} meV/atom above the 0 K hull of {t.tag}")
    out = {}
    for tag, why in dropped_for.items():
        pl = ledger.read_plan(os.path.join(cfg.phases.database_root, *tag.split("/")))
        if len(why) == seen[tag] and pl is not None and pl.role == "competitor":
            out[tag] = f"pruned: {why[0]}"
    return out


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------

#: vibrational models that need a successful MD of every phase: an element may lack it (see ``_placeholders``)
MD_MODELS = ("h-ts", "ti", "ti_quantum")
_SAME = object()


def _placeholders(elements, comps: dict, relaxed: list[Phase], T: np.ndarray) -> dict[str, tuple[dict, np.ndarray]]:
    """0 K enthalpy (constant in T) of the best relaxed phase of every element of *elements* that has none in *comps*."""
    out = {}
    for el in has_element_references(elements, [c for c, _ in comps.values()]):
        h = [(reference_energy(p.phase_dir), p) for p in relaxed if set(p.composition) == {el}]
        h = [(e, p) for e, p in h if e is not None]
        if h:
            e, p = min(h, key=lambda x: x[0])
            out[p.tag] = (p.composition, np.full_like(T, e))
    return out


def _not_decisive(method, target_dir: PhaseDir, decomposition: dict, placeholders, T: float) -> list[str]:
    """Reasons why the hull distance at *T* must not be turned into a verdict ([] = it may)."""
    out = [f"{tag}: no finite-temperature free energy, 0 K enthalpy used" for tag in decomposition if tag in placeholders]
    if method in MD_MODELS:
        from heatup.analyze import hts, ti
        why = hts.unreliable if method == "h-ts" else ti.unreliable
        root = os.path.dirname(os.path.dirname(target_dir.path))
        for tag in [target_dir.tag] + [t for t in decomposition if t != target_dir.tag and t not in placeholders]:
            d = target_dir if tag == target_dir.tag else PhaseDir.of(os.path.join(root, *tag.split("/")))
            out += [f"{tag}: {r}" for r in why(d, T)]
    return out


def _missing_products(target: Phase, relaxed: list[Phase], left_out: list[str]) -> list[str]:
    """Phases without a free energy whose absence changes the hull under the target already at 0 K.  Without them the target looks more stable
    than it is, by any amount: Li10GeP2S12 came out 170 meV/atom BELOW the hull at 800 K because Li4GeS4 had no MD run yet."""
    refs = {p.tag: (p.composition, reference_energy(p.phase_dir)) for p in relaxed}
    refs = {t: v for t, v in refs.items() if v[1] is not None}
    e0, out = reference_energy(target.phase_dir), []
    if e0 is None:
        return out
    try:
        full = hull_distance(target.composition, e0, refs)
        for tag in left_out:
            if tag in full["decomposition"]:
                try:
                    d = full["e_hull_eV"] - hull_distance(target.composition, e0, {t: v for t, v in refs.items() if t != tag})["e_hull_eV"]
                except Exception:  # noqa: BLE001 - no hull at all without it
                    d = np.inf
                if d > 1e-3:
                    out.append(f"{tag}: no free energy (no MD run?), and without it the hull is {1e3 * d:.0f} meV/atom too high already at 0 K")
    except Exception:  # noqa: BLE001
        return [f"{t}: left out of the hull" for t in left_out]
    return out


def _drop_harmless(reasons: list[str], target_tag: str, e_hull: float, decomposition: dict | None = None) -> tuple[list[str], list[str]]:
    """``(reasons that still forbid a verdict, reasons that cannot change it)``.

    * unstable: hopping ions of the TARGET make its G too low, so a target above ``gates.hull_fail_eV`` even so is unstable a fortiori;
    * stable: a decomposition product whose G is too low makes the target look LESS stable than it is; and a doubt about a product that has
      its own MD run there moves the hull only by its share: with ``gates.hts_doubt_eV`` on every doubtful product the target must still be
      on the hull.  A product WITHOUT a free energy at that temperature (0 K enthalpy, no run) has no such limit: never harmless."""
    from heatup.analyze.hts import TOO_LOW
    own = [r for r in reasons if r.startswith(f"{target_tag}: ")]
    if e_hull > cfg.gates.hull_fail_eV:
        if reasons and all(r.startswith(f"{target_tag}: {TOO_LOW}") for r in reasons):
            return [], reasons
    elif decomposition and reasons and not own and not any("0 K enthalpy" in r or "no MD run" in r for r in reasons):
        doubtful = {tag for tag in decomposition for r in reasons if r.startswith(f"{tag}: ") and not r.startswith(f"{tag}: {TOO_LOW}")}
        if e_hull + cfg.gates.hts_doubt_eV * sum(decomposition[t] for t in doubtful) <= cfg.gates.hull_ok_eV:
            return [], reasons
    return reasons, []


def space_group_at(phase_dir, T: float) -> dict | None:
    """Space group after the NPT run nearest to *T* (:mod:`heatup.analyze.symmetry`); None without a run.  Information only: never raises."""
    try:
        from heatup.analyze.trajectory import run_symmetry
        phase = PhaseDir.of(phase_dir)
        runs = ledger.md_temperatures(phase)
        r = run_symmetry(phase, min(runs, key=lambda t: abs(t - T))) if runs else None
        return r if r and r.get("space_group") else None
    except Exception as exc:  # noqa: BLE001
        log.warning("%s: space group at %g K not determined: %s", phase_dir, T, exc)
        return None


def compare_space_groups(target_tag: str, target_comp: dict, target_sg: dict | None, others: dict) -> list[str]:
    """Phases with the composition of the target that have ITS space group after the NPT runs: possibly one and the same phase by then, and the
    distance between the two only noise.  *others*: ``{tag: (composition, space group result)}``."""
    if not target_sg:
        return []
    out = []
    for tag, (comp, sg) in others.items():
        if not sg or set(comp) != set(target_comp) or max(abs(comp[e] - target_comp[e]) for e in comp) > 1e-6:
            continue
        if sg["number"] == target_sg["number"]:                              # ions may move in one of the two only: then its framework is compared
            common = [a for a in target_sg["atoms"] if a in sg["atoms"]]
            what = f"the {'-'.join(common)} framework of both is" if sg["framework_only"] or target_sg["framework_only"] else "both are"
            was = f"{target_sg['start']} and {sg['start']}" if target_sg["start"] != sg["start"] else f"{sg['start']} in both"
            out.append(f"{target_tag} and {tag}: {what} {sg['space_group']} after the NPT run at {target_sg['temperature_K']:g} K (relaxed: {was}) - "
                       "they may be the same phase there")
    return out


def assess_thermodynamic_stability(target_dir, operating_T: float | None = None, window=_SAME, write: bool = True) -> dict:
    """Thermodynamic check for one target.  ``operating_T=None`` -> the phase's own value from ``plan.json``;
    ``window``: 0 K pruning window (default: the plan's); ``write=False`` leaves the files in ``stability/`` alone."""
    target_dir = PhaseDir.of(target_dir)
    hc = cfg.hull
    T = np.asarray(hc.temperatures, float)
    op = ledger.operating_T(target_dir) if operating_T is None else float(operating_T)
    if not (T.min() <= op <= T.max()):
        return {"available": False, "status": STATUS_MISSING,
                "message": f"operating T = {op:g} K outside the hull grid [{T.min():g}, {T.max():g}] K"}
    target = phase_from_dir(target_dir, "target")
    if target is None or not target_dir.has_relaxation():
        return {"available": False, "status": STATUS_MISSING,
                "message": "target has no converged relaxation (run step 'relax' in notebook 2)."}

    stab = target_dir.stability_dir
    os.makedirs(stab, exist_ok=True)
    flags: list[str] = []
    method = ledger.vibrational_model(target_dir)

    # 1. competitors on disk
    usable, refused = usable_competitors(target_dir)
    flags += [refusal_note(tag, c) for tag, c in refused.items()]
    competitors = [p for p in usable if p.phase_dir.has_relaxation()]
    log.info("%d relaxed competing phase(s) found", len(competitors))

    # 2. 0 K pruning (same rule and window as the compute stage)
    window = ledger.prune_window(target_dir) if window is _SAME else window
    try:
        keep, dropped, z = prune_competitors(target, competitors, window)
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "status": STATUS_MISSING, "flags": flags,
                "message": f"0 K hull could not be built: {exc}" + (f" ({len(refused)} competitor(s) refused: other settings)" if refused else "")}
    log.info("0 K pruning (%s): %d kept, %d dropped",
             "no window" if window is None else f"> {1e3 * window:.0f} meV", len(keep), len(dropped))
    if write:
        write_json(os.path.join(stab, "zero_K_hull.json"), {
            "prune_window_eV": window, "e_above_hull_0K": z["e_above_hull_0K"],
            "kept": [p.tag for p in keep], "dropped": [p.tag for p in dropped]})

    # 3. G(T) for everyone, same method
    gt = free_energy(target_dir, T, method)
    if not gt.get("available"):
        return {"available": False, "status": STATUS_MISSING,
                "message": f"target free energy unavailable: {gt.get('message')}"}
    flags += [f"target: {f}" for f in gt["flags"]]
    comps: dict[str, tuple[dict, np.ndarray]] = {}
    labels: dict[str, str] = {}
    left_out: list[str] = []
    for p in keep:
        g = free_energy(p.phase_dir, T, method)
        if not g.get("available"):
            flags.append(f"{p.tag}: {g.get('message')} - left out of the hull (computed in notebook 2?)")
            left_out.append(p.tag)
            continue
        flags += [f"{p.tag}: {f}" for f in g["flags"]]
        comps[p.tag] = (p.composition, g["G_eV_per_atom"])
        labels[p.tag] = (p.phase_dir.energy() or {}).get("calculator", "?")
    tlabel = (target_dir.energy() or {}).get("calculator", "?")
    mism = sorted({v for v in labels.values() if v != tlabel})
    if mism:
        flags.append(f"energy-scale mismatch: target {tlabel} vs competitors {mism} "
                     "- hull distances are not comparable across calculators")

    # 4. hull
    placeholders = _placeholders(target.elements, comps, competitors, T) if method in MD_MODELS else {}
    if placeholders:
        comps = {**comps, **placeholders}
        flags.append(f"{', '.join(placeholders)}: 0 K enthalpy used as placeholder (no {method} free energy)")
    try:
        scan = hull_scan(target.composition, gt["G_eV_per_atom"], comps)
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "status": STATUS_MISSING,
                "message": f"hull could not be built: {exc}", "flags": flags}
    e_T = float(np.interp(op, T, scan["e_hull_eV"]))
    i_op = int(np.argmin(np.abs(T - op)))
    decomp = scan["decomposition"][i_op]

    # 5. anharmonic overlay for the target
    overlay = None
    overlay_on = hc.target_overlay is not False and str(hc.target_overlay).lower() == "anharmonic"   # False (or the old "off") = no overlay
    if overlay_on and method in ("harmonic", "quasiharmonic"):
        try:
            gv = free_energy(target_dir, T, "H-TS")
            if gv.get("available"):
                # dF_anh (the selected model subtracted *with the same terms and T grid*)
                dF = gv["G_eV_per_atom"] - gt["G_eV_per_atom"]
                overlay = {"dF_anh_eV": dF, "e_hull_eV": scan["e_hull_eV"] + dF,
                           "e_hull_at_T_eV": float(np.interp(op, T, scan["e_hull_eV"] + dF)),
                           "md_temperatures": ledger.md_temperatures(target_dir)}
        except Exception as exc:  # noqa: BLE001
            flags.append(f"anharmonic overlay failed: {exc}")

    if len(comps) < len(target.elements):
        flags.append("few competing phases - hull may be incomplete")
    status = (STATUS_OK if e_T <= cfg.gates.hull_ok_eV else
              STATUS_WARN if e_T <= cfg.gates.hull_fail_eV else STATUS_FAIL)
    if status == STATUS_OK and mism:
        status = STATUS_WARN
    if e_T <= cfg.gates.hull_ok_eV:
        msg = (f"On the hull at {op:g} K ({1e3 * e_T:+.1f} meV/atom vs competitors)"
               if e_T <= 1e-4 else f"{1e3 * e_T:.1f} meV/atom above hull at {op:g} K (within tolerance)")
    else:
        dec = ", ".join(f"{v:.2f} {k}" for k, v in sorted(decomp.items(), key=lambda kv: -kv[1]))
        msg = f"{1e3 * e_T:.1f} meV/atom above the hull at {op:g} K; decomposes to {dec}"
    if mism:
        msg += " [calculator mismatch - see flags]"
    undecided = _not_decisive(method, target_dir, decomp, placeholders, op)
    undecided, one_sided = _drop_harmless(undecided, target_dir.tag, e_T, decomp)
    holes = [w for w in [unanswered_query(target.elements)] if w]
    holes += _missing_products(target, competitors, [t for t in left_out if t not in placeholders])      # one more competitor can only push the target up: an unstable one stays unstable
    if e_T <= cfg.gates.hull_fail_eV:
        undecided = holes + undecided
    if one_sided:
        msg += (" (its free energy is underestimated by mobile ions: the true distance is larger)" if e_T > cfg.gates.hull_fail_eV else
                f" (doubts about the decomposition products cannot change it: {1e3 * cfg.gates.hts_doubt_eV:.0f} meV/atom on each would not)")
        flags += one_sided
    per_T: dict[int, list[str]] = {}                       # the same question at every MD temperature of the target: melting at the
    if method in MD_MODELS:                                # hottest run says nothing about the colder ones
        for t in ledger.md_temperatures(target_dir):
            if T.min() <= t <= T.max():
                d_t = scan["decomposition"][int(np.argmin(np.abs(T - t)))]
                why = _not_decisive(method, target_dir, d_t, placeholders, float(t))
                e_t = float(np.interp(t, T, scan["e_hull_eV"]))
                per_T[int(t)] = (holes if e_t <= cfg.gates.hull_fail_eV else []) + _drop_harmless(why, target_dir.tag, e_t, d_t)[0]
    if undecided:
        status = STATUS_WARN
        msg += f" - NOT decisive ({'; '.join(undecided)})" + ("; use the model TI" if method == "h-ts" else "")

    # 6. what every phase has become at the operating temperature and at every MD temperature of the target
    from heatup.analyze.symmetry import describe
    groups: dict[int, dict[str, dict | None]] = {}
    in_hull = [q for q in keep if q.tag in comps] if method in MD_MODELS else []
    for t in sorted({int(round(op)), *(int(x) for x in ledger.md_temperatures(target_dir))}) if ledger.md_temperatures(target_dir) else []:
        groups[t] = {target_dir.tag: space_group_at(target_dir, t), **{q.tag: space_group_at(q.phase_dir, t) for q in in_hull}}
        flags += compare_space_groups(target_dir.tag, target.composition, groups[t][target_dir.tag], {q.tag: (q.composition, groups[t][q.tag]) for q in in_hull})
    now = groups.get(int(round(op)), {})
    named = [t for t in [target_dir.tag, *sorted(decomp, key=lambda k: -decomp[k])] if now.get(t)]
    if named:
        msg += "; space groups after the NPT run: " + ", ".join(f"{t} {describe(now[t])}" for t in dict.fromkeys(named))

    res = {"available": True, "status": status, "message": msg, "method": method, "space_group": now.get(target_dir.tag),
           "space_groups_per_T": {t: {k: describe(v) for k, v in g.items() if v} for t, g in groups.items()},
           "operating_T_K": op, "e_hull_at_T_eV": e_T,
           "decomposition": decomp, "n_competing": len(comps), "undecided": undecided, "undecided_per_T": per_T, "left_out": left_out,
           "n_pruned_0K": len(dropped), "temperatures": T, "e_hull_eV": scan["e_hull_eV"],
           "stable_phases": scan["stable_phases"][i_op],
           "overlay": overlay, "flags": flags,
           "G_target_eV": gt["G_eV_per_atom"], "contributions": gt["contributions"],
           "competitors": {k: {"formula": next(p.formula for p in competitors if p.tag == k), "space_group": now.get(k)} for k in comps}}
    if write:
        write_json(os.path.join(stab, "hull_vs_T.json"), res)
        write_json(os.path.join(stab, "secondary_phases.json"),
                   [p.to_dict() for p in keep] + [dict(p.to_dict(), pruned=True) for p in dropped])
    return res


# ---------------------------------------------------------------------------
# 0 K hull for the pre-MD stage (no phonons, no MD)
# ---------------------------------------------------------------------------

def zero_k_hull(target_dir) -> dict:
    """Signed distance of the target's relaxed enthalpy to the 0 K hull of its competitors.

    Needs only relaxations.  ``{"available": False, "message": ...}`` when the hull cannot
    be built (no competitors / missing elemental references).
    """
    target_dir = PhaseDir.of(target_dir)
    target = phase_from_dir(target_dir, "target")
    if target is None or not target_dir.has_relaxation():
        return {"available": False, "message": "target has no converged relaxation"}
    usable, refused = usable_competitors(target_dir)
    comps = [p for p in usable if p.phase_dir.has_relaxation()]
    ref = {}
    labels = set()
    for p in comps:
        h = reference_energy(p.phase_dir)
        if h is not None:
            ref[p.tag] = (p.composition, h)
            labels.add((p.phase_dir.energy() or {}).get("calculator", "?"))
    flags = [refusal_note(tag, c) for tag, c in refused.items()]
    tl = (target_dir.energy() or {}).get("calculator", "?")
    if labels - {tl}:
        flags.append(f"energy-scale mismatch: target {tl} vs competitors {sorted(labels - {tl})}")
    try:
        r = hull_distance(target.composition, reference_energy(target_dir), ref)
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "message": f"0 K hull could not be built: {exc}", "flags": flags,
                "n_competing": len(ref)}
    return {"available": True, "e_hull_0K_eV": r["e_hull_eV"], "decomposition": r["decomposition"],
            "stable_phases": r["stable_phases"], "n_competing": len(ref), "flags": flags,
            "undecided": [w for w in [unanswered_query(target.elements)] if w]}
