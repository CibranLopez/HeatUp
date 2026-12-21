"""Tests for heatup.core.contributions (needs the heatup package on PYTHONPATH).   pytest -q test_contributions.py"""
import importlib
import json
import os

import numpy as np
import pytest

import heatup
from heatup.core import contributions as C, ledger
from heatup.core.config import cfg, override
from heatup.core.layout import PhaseDir
from heatup.analyze import thermo

KB = 8.617333262e-5


@pytest.fixture(autouse=True)
def clean_cfg():
    heatup.reset()
    yield
    heatup.reset()


def make_phase(root, tag, h0, n_atoms=1, files=None, plan_options=None):
    d = os.path.join(root, *tag.split("/"))
    os.makedirs(os.path.join(d, "relaxation"), exist_ok=True)
    json.dump({"energy_eV_per_atom": h0, "enthalpy_eV_per_atom": h0, "n_atoms": n_atoms, "converged": True,
               "calculator": "stub"}, open(os.path.join(d, "relaxation", "energy.json"), "w"))
    open(os.path.join(d, "relaxation", "CONTCAR"), "w").write("stub")
    open(os.path.join(d, "POSCAR"), "w").write("stub")
    for rel, content in (files or {}).items():
        os.makedirs(os.path.dirname(os.path.join(d, rel)), exist_ok=True)
        json.dump(content, open(os.path.join(d, rel), "w"))
    if plan_options is not None:
        ledger.write_plan(d, ledger.Plan(role="target", steps=["relax"], gates=["thermodynamic"], options=plan_options))
    return PhaseDir(d)


# ---------------------------------------------------------------- the registry is self-consistent -------------
def test_registry_is_consistent():
    for key, term in C.TERMS.items():
        assert term.default in [m.name for m in term.models], key
        assert term.models[0].name is False, f"{key}: first model must be False (term not included)"
        for m in term.models:
            if m.func:
                mod, fn = m.func.split(":")
                assert callable(getattr(importlib.import_module(mod), fn)), m.func
            for s in m.steps:
                assert s in ledger.STEPS, f"{key}/{m.name}: unknown step {s}"
            for sec in m.settings:
                assert hasattr(cfg, sec), f"{key}/{m.name}: no cfg.{sec}"
            for t, allowed in m.requires:
                assert t in C.TERMS and all(a in [x.name for x in C.TERMS[t].models] for a in allowed)
    for key in C.TERMS:
        assert hasattr(cfg.terms, key), f"cfg.terms has no field {key}"
    vib = {C.model_key(m.name): m for m in C.TERMS["vibrational"].models}
    assert set(ledger.THERMO_STEPS) == set(vib)
    for k, m in vib.items():                                         # the planner and the registry ask for the same steps
        assert tuple(ledger.THERMO_STEPS[k]) == tuple(m.steps), k


# ---------------------------------------------------------------- precedence ---------------------------------
def test_defaults():
    assert C.resolve() == {"vibrational": "harmonic", "electronic": False, "magnetic": False,
                           "configurational": False, "orientational": False, "defects": False}


def test_precedence(tmp_path):
    ph = make_phase(str(tmp_path), "M/a", 0.0, plan_options={"terms.vibrational": "quasiharmonic",
                                                              "terms.configurational": "enumerated"})
    assert C.resolve(ph)["vibrational"] == "quasiharmonic" and C.resolve(ph)["configurational"] == "enumerated"   # as prepared
    cfg.terms.vibrational = "H-TS"                                   # cfg.terms beats the plan
    assert C.resolve(ph)["vibrational"] == "H-TS"
    assert C.resolve(ph, vibrational="ZPE")["vibrational"] == "ZPE"  # explicit argument beats everything
    assert ledger.vibrational_model(ph) == "h-ts" and ledger.vibrational_model(ph, "QHA") == "quasiharmonic"
    heatup.reset()
    cfg.terms.electronic = "dos"
    assert C.resolve()["electronic"] == "dos"


def test_old_names_are_read_and_unknown_ones_rejected():
    for old, new in (("qha", "quasiharmonic"), ("HA", "harmonic"), ("VDOS", "H-TS"), ("anharmonic", "H-TS"), ("off", False)):
        cfg.terms.vibrational = old
        assert C.resolve()["vibrational"] == new, old
    assert C.canonical("terms.vibrational", "VDOS") == "H-TS"
    cfg.terms.vibrational = "nonsense"
    with pytest.raises(ValueError, match="choose from"):
        C.resolve()
    with pytest.raises(ValueError):
        C.resolve(bogus="x")


def test_only_switches_everything_else_off():
    cfg.terms.only(configurational="ideal")
    assert C.resolve() == {"vibrational": False, "electronic": False, "magnetic": False,
                           "configurational": "ideal", "orientational": False, "defects": False}
    with pytest.raises(ValueError):
        cfg.terms.only(nonsense="x")
    cfg.terms.only(vibrational="nonsense")
    with pytest.raises(ValueError):
        C.resolve()
    cfg.terms.only()
    assert ledger.vibrational_model(None) is False


# ---------------------------------------------------------------- rules --------------------------------------
def test_requirements_are_enforced(monkeypatch):
    """A model that requires another term's model cannot be assembled without it (none does today: tested with a stub)."""
    stub = C.Model("needs_qha", "heatup.analyze.thermo:f_conf", "F_stub", requires=(("vibrational", ("quasiharmonic",)),))
    term = C.TERMS["defects"]
    monkeypatch.setitem(C.TERMS, "defects", C.Term(term.key, term.label, term.default, term.models + (stub,)))
    cfg.terms.only(vibrational="harmonic", defects="needs_qha")
    assert any(l == "error" for l, _ in C.check())
    with pytest.raises(ValueError, match="requires vibrational"):
        C.assemble()
    assert "F_stub" not in [n for n, _ in C.assemble(drop_invalid=True)._contrib]      # diagnostics may drop it, never silently
    cfg.terms.vibrational = "quasiharmonic"
    assert not any(l == "error" for l, _ in C.check())
    assert "F_stub" in [n for n, _ in C.assemble()._contrib]


def test_warnings():
    cfg.terms.only(vibrational=False, orientational="rotors")
    assert any("libration" in m for l, m in C.check() if l == "warn")
    cfg.terms.only(vibrational="H-TS")
    assert any("experimental" in m for l, m in C.check() if l == "warn")
    cfg.terms.only(orientational="rotors", configurational="enumerated", vibrational="harmonic")
    assert any("ONCE" in m for l, m in C.check())
    cfg.terms.only(configurational="ideal", defects="pairs")
    assert any("vacancies" in m for l, m in C.check())
    heatup.reset()
    assert all(l != "warn" for l, _ in C.check())                    # the defaults are quiet


# ---------------------------------------------------------------- what a selection needs ---------------------
def test_required_steps():
    assert C.required_steps(C.resolve(vibrational=False)) == ()
    cfg.terms.vibrational = "quasiharmonic"
    assert C.required_steps() == ("quasiharmonic",)
    cfg.terms.vibrational = "TI_quantum"
    assert C.required_steps() == ("harmonic", "md", "frenkel_ladd")  # registry (execution) order
    cfg.terms.only(vibrational="H-TS")
    assert C.required_steps() == ("md",)
    assert C.required_steps(exclude=("vibrational",)) == ()


def test_planner_uses_the_selection(tmp_path):
    cfg.terms.vibrational = "TI"
    for role in ("target", "competitor"):                            # the SAME terms for every phase
        steps = ledger.steps_for(["thermodynamic"], ledger.vibrational_model(None), role)
        assert "md" in steps and "frenkel_ladd" in steps, role
    cfg.terms.only(configurational="ideal")                          # no calculation beyond the relaxation
    assert ledger.steps_for(["thermodynamic"], ledger.vibrational_model(None), "target") == ["relax"]


def test_plan_stores_every_term_and_conflicts_are_flagged():
    cfg.terms.vibrational = "quasiharmonic"
    opts = C.plan_options()
    assert opts["terms.vibrational"] == "quasiharmonic" and set(opts) == {f"terms.{k}" for k in C.TERMS}
    existing = ledger.Plan(steps=["relax", "quasiharmonic"],
                           options={"terms.vibrational": "harmonic", "terms.configurational": "ideal"})
    conf = ledger.plan_conflicts(existing, ["relax", "quasiharmonic"],
                                 {"terms.vibrational": "quasiharmonic", "terms.configurational": "ideal"})
    assert conf == {"terms.vibrational": ("harmonic", "quasiharmonic")}
    same = ledger.plan_conflicts(existing, ["relax"], {"terms.vibrational": "HA", "terms.configurational": "ideal"})
    assert same == {}                                                # an old and a new name of one model are no conflict


# ---------------------------------------------------------------- assembling ----------------------------------
def test_assembler_contains_exactly_the_selected_terms():
    assert [n for n, _ in C.assemble()._contrib] == ["F_vib[harmonic]"]                          # the defaults
    cfg.terms.only(vibrational="quasiharmonic", configurational="enumerated", orientational="rotors", defects="pairs")
    assert [n for n, _ in C.assemble()._contrib] == ["F_vib[quasiharmonic]", "F_conf[enumerated]", "F_orientational",
                                                     "F_defects"]
    cfg.terms.only()
    assert C.assemble()._contrib == []                                # G = H0: the 0 K hull
    cfg.terms.only(electronic="dos", magnetic="ihj", configurational="ideal")
    assert [n for n, _ in C.assemble()._contrib] == ["F_el", "F_mag", "F_conf"]


def test_zero_point_only(tmp_path, monkeypatch):
    class Modes:
        def zpe(self):
            return 0.123
    monkeypatch.setattr(thermo, "load_harmonic", lambda p: {"modes": Modes(), "imag_fraction": 0.0})
    ph = make_phase(str(tmp_path), "M/z", -1.0)
    cfg.terms.only(vibrational="ZPE")
    res = thermo.free_energy(ph, [0.0, 500.0, 1000.0])
    assert np.allclose(res["G_eV_per_atom"], -1.0 + 0.123)            # H0 + ZPE, flat in T


def test_explicit_model_overrides_the_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(thermo, "load_harmonic", lambda p: None)
    import heatup.analyze.hts as hts
    monkeypatch.setattr(hts, "f_vib_hts", lambda p, T: np.full(len(np.atleast_1d(T)), -0.5))
    monkeypatch.setattr(hts, "flags", lambda p: [])
    ph = make_phase(str(tmp_path), "M/o", -1.0)
    cfg.terms.vibrational = "harmonic"
    res = thermo.free_energy(ph, [300.0], model="H-TS")              # e.g. the hull's MD overlay
    assert res["method"] == "H-TS" and np.allclose(res["G_eV_per_atom"], -1.5)


# ---------------------------------------------------------------- reporting -----------------------------------
def test_describe_and_inventory(tmp_path, capsys):
    rows = C.describe()
    assert [r["term"] for r in rows] == list(C.TERMS) and rows[0]["compute steps"] == "harmonic"
    C.show(settings=True)
    out = capsys.readouterr().out
    assert "vibrational" in out and "cfg.harmonic" in out and "compute steps for every phase: relax, harmonic" in out
    cfg.terms.only(configurational="ideal")
    a = make_phase(str(tmp_path), "M/a", 0.0, files={"disorder/site_occupancies.json": {"sites": [{"species": {"A": 1.0}}]}})
    b = make_phase(str(tmp_path), "M/b", 0.0)
    inv = C.inventory([a, b])
    assert {r["phase"]: r["data"] for r in inv} == {"M/a": True, "M/b": False}
    assert all(r.get("inconsistent") for r in inv)                    # mixed presence is flagged


# ---------------------------------------------------------------- a hull of configurational entropy only -----
def test_hull_with_configurational_entropy_only(tmp_path):
    """A, B, an ordered AB (stable at 0 K) and a disordered AB (higher in energy, ideal mixing on one A/B site).
    With vibrational=False the free energy is H0 - T S_conf: the disordered phase enters the hull at high T."""
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition
    root = str(tmp_path)
    cfg.phases.database_root = root
    dis = {"disorder/site_occupancies.json": {"sites": [{"species": {"A": 0.5, "B": 0.5}}]}}
    phases = {"A": ("A/ref", 0.0, 1, {}), "B": ("B/ref", 0.0, 1, {}),
              "AB ordered": ("AB/ordered", -0.050, 2, {}), "AB disordered": ("AB/disordered", -0.020, 2, dis)}
    comp = {"A": "A", "B": "B", "AB ordered": "AB", "AB disordered": "AB"}
    ph = {k: make_phase(root, tag, h0, n, f) for k, (tag, h0, n, f) in phases.items()}
    cfg.terms.only(configurational="ideal")

    def e_above_hull(T):
        g = {k: float(thermo.free_energy(p, [T])["G_eV_per_atom"][0]) for k, p in ph.items()}
        entries = [PDEntry(Composition(comp[k]), g[k] * Composition(comp[k]).num_atoms, name=k) for k in ph]
        pd = PhaseDiagram(entries)
        return {e.name: pd.get_e_above_hull(e) for e in entries}, g

    d0, g0 = e_above_hull(0.0)
    assert g0["AB disordered"] == pytest.approx(-0.020)                       # T = 0: only H0 (static hull)
    assert d0["AB ordered"] == pytest.approx(0.0, abs=1e-12) and d0["AB disordered"] == pytest.approx(0.030, abs=1e-9)
    d300, _ = e_above_hull(300.0)
    assert d300["AB disordered"] > 0.005                                      # still above the hull at 300 K
    T1 = 1000.0
    d1, g1 = e_above_hull(T1)
    assert g1["AB disordered"] == pytest.approx(-0.020 - T1 * KB * np.log(2))
    assert d1["AB disordered"] == pytest.approx(0.0, abs=1e-12) and d1["AB ordered"] > 0.02   # the order is lost
    # the same database with the term switched off never changes
    cfg.terms.only()
    d_off, _ = e_above_hull(T1)
    assert d_off["AB ordered"] == pytest.approx(0.0, abs=1e-12) and d_off["AB disordered"] == pytest.approx(0.030, abs=1e-9)


def test_project_selection_follows_the_plans_and_flags_disagreement(tmp_path):
    root = str(tmp_path)
    a = make_phase(root, "M/a", 0.0, plan_options={"terms.vibrational": "quasiharmonic"})
    b = make_phase(root, "M/b", 0.0, plan_options={"terms.vibrational": "QHA"})              # old name of the same model
    sel, diff = C.project_selection([a, b])
    assert sel["vibrational"] == "quasiharmonic" and diff == {}       # as prepared
    c = make_phase(root, "M/c", 0.0, plan_options={"terms.vibrational": "harmonic", "terms.configurational": "ideal"})
    sel, diff = C.project_selection([a, b, c])
    assert diff == {"vibrational": ["harmonic", "quasiharmonic"], "configurational": [False, "ideal"]}
    cfg.terms.vibrational = "ZPE"                                    # an explicit choice overrides every plan
    assert C.project_selection([a, b, c])[1].get("vibrational") is None
    rows = C.inventory([a])                                          # each phase with its OWN selection (cfg.terms still ZPE)
    assert {r["term"]: r["model"] for r in rows}["vibrational"] == "ZPE"


def test_show_reads_the_database(tmp_path, capsys):
    root = str(tmp_path)
    cfg.phases.database_root = root
    make_phase(root, "M/a", 0.0, plan_options={"terms.vibrational": "quasiharmonic"})
    make_phase(root, "M/b", 0.0, plan_options={"terms.vibrational": "harmonic"})
    C.show(settings=False)
    out = capsys.readouterr().out
    assert "different vibrational models" in out
