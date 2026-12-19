"""heatup.core.contributions  --  the ONE place where the terms of the hull's free energy are declared and selected
=================================================================================================================
    G(T) = H0  +  sum over the SELECTED terms  [ F_term(T) ]                 (H0 = relaxed 0 K enthalpy: always there)

Every term is a row of ``TERMS`` with a handful of selectable MODELS.  The selection is one string per term::

    cfg.terms.vibrational     = "quasiharmonic"  # False | "ZPE" | "harmonic" | "quasiharmonic" | "H-TS" | "TI" | "TI_quantum"
    cfg.terms.electronic      = False            # False | "dos"
    cfg.terms.magnetic        = False            # False | "ihj"
    cfg.terms.configurational = "ideal"          # False | "ideal" | "enumerated" | "monte_carlo"
    cfg.terms.orientational   = False            # False | "rotors"
    cfg.terms.defects         = False            # False | "pairs"
    cfg.terms.only(configurational="ideal")      # ONE call: these on, every other term False  (a hull of configurational entropy only)

``False`` means "this term is not included".  (The string ``"off"`` of earlier versions is still read, e.g. from old ``plan.json``.)

``None`` (the default of every field) means *as prepared in notebook 1* (stored in each phase's ``plan.json``), and if
nothing was prepared, the term's default.  So notebook 1 chooses, notebook 3 follows - or overrides any single term.

What a selection drives (all from this table, so no term is special):
    * notebook 1 / ``plan.py``   -> the compute steps every phase (target AND competitors) needs: ``required_steps``
    * notebook 2 / ``execute.py``-> runs those steps (settings: the config sections listed per model)
    * notebook 3 / ``thermo.py`` -> ``assemble`` builds the Gibbs assembler from the selected models only
    * ``check`` -> explicit double-counting / compatibility rules, enforced before anything is computed
    * ``show`` / ``inventory``   -> what is selected, what it needs, and which phases have it

Static energy and "finite-T energy": H0 is always the base.  The thermal part of the *energy* belongs to the nuclear
model, not to a separate switch: harmonic keeps the 0 K cell, quasi-harmonic contains E0(V_T), the effective-harmonic
(anharmonic) route would contain U0(T).
``vibrational = False`` is the static (0 K) hull; ``"ZPE"`` adds only the zero-point energy; at T = 0 every other term
vanishes.

Adding a term = adding one ``Term`` below (function, steps, files, settings, rules).  Nothing else needs to change.
"""
from __future__ import annotations

import dataclasses as dc
import importlib
import logging
import os
from typing import Callable

import numpy as np

from heatup.core.config import cfg

log = logging.getLogger("heatup")


# =================================================================================================================
# declarations
# =================================================================================================================

@dc.dataclass(frozen=True)
class Model:
    name: "str | bool"                          # the model's name; ``False`` = the term is not included
    func: str | None = None                     # "module:function"  ``fn(phase, T) -> eV/atom`` (None for ``False``)
    tag: str | None = None                      # name of the contribution in the results (default F_<term>)
    steps: tuple = ()                           # compute steps (``ledger.STEPS``) every phase needs for this model
    files: tuple = ()                           # data files (relative to the phase) the model reads; absent -> contributes 0
    settings: tuple = ()                        # config sections that parametrise it (shown by ``show``)
    requires: tuple = ()                        # ((term, (allowed models, ...)), ...)
    status: str = "ok"                          # "ok" | "experimental"
    doc: str = ""

    @property
    def label(self) -> str:
        return "False" if self.name is False else str(self.name)


@dc.dataclass(frozen=True)
class Term:
    key: str
    label: str
    default: "str | bool"
    models: tuple
    doc: str = ""

    def model(self, name) -> Model:
        given, name = name, model_key(name)
        if self.key == "vibrational" and name is not False:
            name = ALIASES.get(name, name)
        for m in self.models:
            if model_key(m.name) == name:
                return m
        raise ValueError(f"cfg.terms.{self.key} = {given!r}: choose from {[m.label for m in self.models]}")


def model_key(name) -> "str | bool":
    """Canonical form of a model name for comparisons: ``False`` (also the old spelling ``"off"``) or the lower-case name."""
    if name is False or (isinstance(name, str) and name.lower() == "off"):
        return False
    return str(name).lower()


_OFF = lambda why: Model(False, doc=why)

#: names of earlier versions, still read from old ``plan.json`` files and notebooks
ALIASES = {"ha": "harmonic", "qha": "quasiharmonic", "hts": "h-ts",
           "anharmonic": "h-ts", "vdos": "h-ts"}       # put the MD phonons into the harmonic free energy (double counting): replaced

TERMS: dict[str, Term] = {t.key: t for t in [
    Term("vibrational", "Lattice vibrations (nuclear free energy)", "harmonic", (
        _OFF("static hull: G = H0 (relaxed 0 K enthalpy)"),
        Model("ZPE", "heatup.analyze.thermo:f_vib_zpe", "F_vib[ZPE]", steps=("harmonic",), settings=("harmonic",),
              doc="zero-point energy of the harmonic phonons, temperature independent"),
        Model("harmonic", "heatup.analyze.thermo:f_vib_harmonic", "F_vib[harmonic]", steps=("harmonic",),
              settings=("harmonic",), doc="second-order force constants at the 0 K cell"),
        Model("quasiharmonic", "heatup.analyze.thermo:f_vib_quasiharmonic", "F_vib[quasiharmonic]",
              steps=("quasiharmonic",), settings=("harmonic", "quasiharmonic"),
              doc="E0(V) + F_vib(V,T) with the volume minimised at every T (contains thermal expansion)"),
        Model("H-TS", "heatup.analyze.hts:f_vib_hts", "F_vib[H-TS]", steps=("md",),
              settings=("md", "analysis"), status="experimental",
              doc="G = <H> - T S: enthalpy measured in the MD, entropy from the MD velocity spectrum; no 0 K phonons needed; "
                  "not decisive for phases with hopping ions (flagged; use TI)"),
        Model("TI", "heatup.analyze.ti:f_vib_ti", "F_vib[TI]", steps=("md", "frenkel_ladd"),
              settings=("ti", "md", "analysis"), status="experimental",
              doc="thermodynamic integration: Frenkel-Ladd anchor at ti.T_ref + Gibbs-Helmholtz over the NPT MD runs; "
                  "exact CLASSICAL G of the potential (any anharmonicity, imaginary harmonic modes, mobile ions); MD "
                  "temperatures must cover the hull grid (heatup.analyze.ti.ladder)"),
        Model("TI_quantum", "heatup.analyze.ti:f_vib_ti_quantum", "F_vib[TI+quantum]",
              steps=("harmonic", "md", "frenkel_ladd"), settings=("ti", "md", "analysis", "harmonic"),
              status="experimental",
              doc="TI plus the harmonic quantum correction F_Q - F_cl (zero-point energy); needs real harmonic modes"),
    ), "The nuclear free energy: ONE model per phase; they approximate the same quantity and replace each other."),

    Term("electronic", "Electronic excitations (Mermin)", False, (
        _OFF("no electronic entropy"),
        Model("dos", "heatup.analyze.thermo:f_el", "F_el", files=("electronic/edos.json",),
              doc="F_el(T) - F_el(0) from the electronic DOS at fixed ions; metals only"),
    ), "Negligible for gapped materials; needs a DOS (DFT), an MLIP has none."),

    Term("magnetic", "Magnetic entropy (Inden-Hillert-Jarl, thermal part)", False, (
        _OFF("no magnetic term"),
        Model("ihj", "heatup.analyze.thermo:f_mag", "F_mag", files=("magnetic/moments.json",),
              doc="IHJ thermal magnetic free energy with S(0) = 0; needs Tc and beta per phase"),
    ), "Empirical (CALPHAD) model; competitors need their own Tc and beta."),

    Term("configurational", "Configurational disorder", False, (
        _OFF("ordered phases only"),
        Model("ideal", "heatup.analyze.thermo:f_conf", "F_conf", files=("disorder/site_occupancies.json",),
              doc="-T S of ideal mixing on the sites (upper bound)"),
        Model("enumerated", "heatup.analyze.ensembles:f_conf_enumerated", "F_conf[enumerated]",
              files=("disorder/configurations.json",),
              doc="Boltzmann ensemble of enumerated configurations of one cell, each with its own F_vib"),
        Model("monte_carlo", "heatup.analyze.ensembles:f_conf_monte_carlo", "F_conf[monte_carlo]",
              files=("disorder/monte_carlo.json",),
              doc="lattice-model Monte Carlo (cluster expansion) free energy by integration of <E> over beta"),
    ), "ONE model: they describe the same degrees of freedom."),

    Term("orientational", "Orientational disorder / hindered rotors", False, (
        _OFF("molecular units are static"),
        Model("rotors", "heatup.analyze.ensembles:f_orientational", "F_orientational", files=("disorder/rotors.json",),
              doc="hindered rotors (quantum levels) and independent discrete orientations"),
    ), ""),

    Term("defects", "Point defects (composition-conserving pairs)", False, (
        _OFF("perfect crystal"),
        Model("pairs", "heatup.analyze.ensembles:f_defects", "F_defects", files=("disorder/defects.json",),
              doc="Frenkel/Schottky/antisite pairs, dilute and non-interacting"),
    ), ""),
]}


# =================================================================================================================
# selection
# =================================================================================================================

def resolve(phase=None, **explicit) -> dict:
    """The model chosen for every term:  explicit argument > ``cfg.terms.<term>`` > what *phase* was prepared with
    (``plan.json``) > the term's default."""
    opts: dict = {}
    if phase is not None:
        from heatup.core import ledger
        plan = ledger.read_plan(phase)
        opts = plan.options if plan else {}
    unknown = [k for k in explicit if k not in TERMS]
    if unknown:
        raise ValueError(f"unknown term(s) {unknown}; terms: {list(TERMS)}")
    sel: dict = {}
    for key, term in TERMS.items():
        v = explicit.get(key)
        if v is None:
            v = getattr(cfg.terms, key)
        if v is None:
            v = opts.get(f"terms.{key}")
        sel[key] = term.model(term.default if v is None else v).name
    return sel


def project_selection(phases=None) -> tuple[dict, dict]:
    """``(selection, disagreements)`` for a whole database: every phase resolves ITS OWN selection (so a term left at
    None follows what that phase was prepared with); ``disagreements = {term: [models]}`` lists the terms on which
    phases differ - such phases must not be mixed in one hull (``ledger.plan_conflicts`` refuses them)."""
    from heatup.core.layout import PhaseDir, iter_phase_dirs
    ph = [PhaseDir.of(p) for p in phases] if phases is not None else list(iter_phase_dirs(cfg.phases.database_root))
    sels = [resolve(p) for p in ph] or [resolve()]
    diff = {k: sorted({s[k] for s in sels}, key=str) for k in TERMS if len({s[k] for s in sels}) > 1}
    return dict(sels[0]), diff


def model_of(key: str, name: str) -> Model:
    return TERMS[key].model(name)


def canonical(dotted: str, name) -> "str | bool":
    """Current name of a model that may be given by an old one: ``canonical("terms.vibrational", "VDOS") == "H-TS"``."""
    key = dotted.split(".", 1)[-1]
    try:
        return TERMS[key].model(name).name if name is not None and key in TERMS else name
    except ValueError:
        return name


def plan_options(sel: dict | None = None) -> dict:
    """``{"terms.<term>": model}`` stored in every ``plan.json`` ('as prepared'; also valid config keys)."""
    sel = sel or resolve()
    return {f"terms.{k}": v for k, v in sel.items()}


# =================================================================================================================
# rules
# =================================================================================================================

def check(sel: dict | None = None) -> list[tuple[str, str]]:
    """``[(level, message)]``: ``"error"`` (cannot be assembled) | ``"warn"`` (allowed, logged) | ``"note"`` (shown by ``show``)."""
    sel = sel or resolve()
    out: list[tuple[str, str]] = []
    for key, name in sel.items():
        m = model_of(key, name)
        for term, allowed in m.requires:
            if sel[term] not in allowed:
                out.append(("error", f"{key}={name} requires {term} in {list(allowed)} (selected: {sel[term]})"))
        if m.status == "experimental":
            out.append(("warn", f"{key}={name} is experimental: {m.doc}"))
    if sel["orientational"] and sel["configurational"] in ("enumerated", "monte_carlo"):
        out.append(("warn", "orientational + configurational: count each orientation ONCE (rotors.json "
                            "'orientational_entropy': false, or leave the orientations out of the configurations)"))
    if sel["orientational"] and not sel["vibrational"]:
        out.append(("warn", "orientational with vibrational=False: a rotor subtracts the harmonic libration that "
                            "F_vib would contain - set 'remove_libration': false in rotors.json"))
    if sel["configurational"] == "ideal" and sel["defects"]:
        out.append(("warn", "ideal mixing + defects: vacancies/interstitials must not be both site occupancies and defects"))
    if sel["electronic"] and sel["magnetic"]:
        out.append(("note", "electronic + magnetic: a DOS of the ordered state already contains Stoner-type "
                            "excitations; use one source for the longitudinal spin part"))
    return out


def raise_on_errors(sel: dict | None = None) -> None:
    errs = [m for lvl, m in check(sel) if lvl == "error"]
    if errs:
        raise ValueError("incompatible terms:\n  " + "\n  ".join(errs))


# =================================================================================================================
# what a selection needs / builds
# =================================================================================================================

def required_steps(sel: dict | None = None, phase=None, exclude=()) -> tuple:
    """Compute steps (``ledger.COMPUTE_STEPS`` order) the selected models need - for the target AND every competitor."""
    from heatup.core import ledger
    sel = sel or resolve(phase)
    need: set = set()
    for key, name in sel.items():
        if key not in exclude:
            need.update(model_of(key, name).steps)
    return tuple(s for s in ledger.COMPUTE_STEPS if s in need)


def _load(path: str) -> Callable:
    mod, fn = path.split(":")
    return getattr(importlib.import_module(mod), fn)


def assemble(sel: dict | None = None, phase=None, drop_invalid: bool = False):
    """A ``GibbsAssembler`` with exactly the selected models.  ``drop_invalid`` skips (with a warning) the terms whose
    requirements are not met instead of raising - used for diagnostics that force another vibrational method."""
    from heatup.analyze.thermo import GibbsAssembler
    sel = dict(sel or resolve(phase))
    for lvl, msg in check(sel):
        if lvl == "warn":
            log.warning("terms: %s", msg)
    if drop_invalid:
        for key, name in list(sel.items()):
            for term, allowed in model_of(key, name).requires:
                if sel[term] not in allowed:
                    log.warning("terms: %s=%s dropped (requires %s in %s)", key, name, term, list(allowed))
                    sel[key] = False
    raise_on_errors(sel)
    asm = GibbsAssembler()
    for key, name in sel.items():
        m = model_of(key, name)
        if m.func:
            asm.register(m.tag or f"F_{key}", _load(m.func))
    return asm


# =================================================================================================================
# reporting (notebooks)
# =================================================================================================================

def _section(name: str) -> dict:
    return dc.asdict(getattr(cfg, name))


def describe(sel: dict | None = None, phase=None) -> list[dict]:
    """One row per term: selection, what it needs, its settings sections (feed to ``pandas.DataFrame``)."""
    sel = sel or resolve(phase)
    rows = []
    for key, term in TERMS.items():
        m = model_of(key, sel[key])
        rows.append({"term": key, "model": m.name, "options": " | ".join(x.label for x in term.models),
                     "compute steps": ", ".join(m.steps) or "-", "data files": ", ".join(m.files) or "-",
                     "settings": ", ".join(f"cfg.{s}" for s in m.settings) or "-", "status": m.status,
                     "meaning": m.doc})
    return rows


def show(sel: dict | None = None, phase=None, settings: bool = True) -> None:
    """Print the selection, its compute steps, the rules that apply and the current values of the settings."""
    diff: dict = {}
    if sel is None:
        sel, diff = (resolve(phase), {}) if phase is not None else project_selection()
    print("selected terms (cfg.terms; None = as prepared in notebook 1, else the default)")
    for r in describe(sel):
        on = "* " if r["model"] is not False else "  "
        print(f"{on}{r['term']:16s} = {str(r['model']):12s} [{r['options']}]")
    print("compute steps for every phase:", ", ".join(("relax",) + required_steps(sel)))
    for term, models in diff.items():
        print(f"  WARN: phases were prepared with different {term} models {models}: they cannot share one hull")
    for lvl, msg in check(sel):
        print(f"  {lvl.upper()}: {msg}")
    if settings:
        for key, name in sel.items():
            for s in model_of(key, name).settings:
                print(f"  cfg.{s} (for {key}={name}):", {k: v for k, v in _section(s).items()})


def inventory(phases) -> list[dict]:
    """For every phase and selected term: are its compute steps done, does it have its data file?  A hull is only
    consistent if every phase that should carry a term has it: mixed presence is flagged ``inconsistent``."""
    from heatup.core import ledger
    from heatup.core.layout import PhaseDir
    rows = []
    for p in phases:
        ph = PhaseDir.of(p)
        for key, name in resolve(ph).items():                       # each phase as it was prepared
            m = model_of(key, name)
            if name is False:
                continue
            steps_ok = True
            for s in m.steps:
                if ledger.STEPS[s].per_T:
                    steps_ok &= bool(ledger.md_temperatures(ph))
                else:
                    steps_ok &= ledger.step_state(ph, s, None, calc=False)[0] in ledger.GOOD_STATES
            has = [os.path.exists(ph.join(*f.split("/"))) for f in m.files]
            rows.append({"phase": ph.tag, "term": key, "model": name, "steps done": steps_ok,
                         "data": (all(has) if has else None)})
    for key in {r["term"] for r in rows}:
        d = [r["data"] for r in rows if r["term"] == key and r["data"] is not None]
        if d and any(d) and not all(d):
            for r in rows:
                if r["term"] == key:
                    r["inconsistent"] = True
    return rows
