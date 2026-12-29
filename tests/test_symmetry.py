"""Space group after the NPT run: from noisy trajectories whose answer is known."""
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from heatup.analyze.hull import compare_space_groups
from heatup.analyze.symmetry import best_group, describe, space_group_after, starting_structure


def _perovskite(shift=0.0, c=1.0):
    a = Atoms("BaTiO3", scaled_positions=[(0, 0, 0), (.5, .5, .5 + shift), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)], cell=[4, 4, 4 * c], pbc=True)
    return a.repeat(3)


def _md(mean: Atoms, sigma=0.15, n=300, seed=0, drift=0.0):
    """Frames that vibrate around *mean* (correlated noise), with a drift of the whole crystal, wrapped into the cell."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n, len(mean), 3))
    for i in range(1, n):
        x[i] = 0.7 * x[i - 1] + np.sqrt(1 - 0.49) * rng.normal(0, sigma, (len(mean), 3))
    f = (mean.positions + x + drift * np.arange(n)[:, None, None]) @ np.linalg.inv(mean.cell.array)
    cell = mean.cell.array * (1 + rng.normal(0, 0.004, (n, 1, 1)))
    return f % 1.0, cell


def _run(mean, start, **k):
    mobile = k.pop("mobile", ())
    return space_group_after(*_md(mean, **k), start.numbers, start.get_scaled_positions(), start.cell.array, mobile)


def test_kept_through_noise_and_drift():
    s = _perovskite()
    r = _run(s, s, drift=0.02)
    assert (r["space_group"], r["start"], r["changed"]) == ("Pm-3m", "Pm-3m", False) and 0 < r["noise_A"] < 0.05
    s = bulk("NaCl", "rocksalt", a=5.6, cubic=True).repeat(2)
    assert _run(s, s)["space_group"] == "Fm-3m"


def test_transition_up_and_down():
    cubic, tetragonal = _perovskite(), _perovskite(0.05, 1.02)
    up = _run(cubic, tetragonal)
    assert (up["space_group"], up["start"], up["changed"]) == ("Pm-3m", "P4mm", True) and "was P4mm" in describe(up)
    down = _run(tetragonal, cubic)
    assert (down["space_group"], down["start"], down["changed"]) == ("P4mm", "Pm-3m", True)


def test_a_distortion_below_the_noise_is_no_transition():
    r = _run(_perovskite(), _perovskite(0.004), sigma=0.2)                   # 0.016 A: the relaxed structure passes as cubic as well
    assert r["space_group"] == "Pm-3m" and r["start"] == "P4mm" and r["start_same_limit"] == "Pm-3m" and not r["changed"]


def test_mobile_ions_are_left_out():
    s = bulk("NaCl", "rocksalt", a=5.6, cubic=True).repeat(2)
    f, cell = _md(s)
    na = s.numbers == 11
    f[:, na] += np.cumsum(np.random.default_rng(1).normal(0, 0.02, (len(f), na.sum(), 3)), axis=0)
    r = space_group_after(f, cell, s.numbers, s.get_scaled_positions(), s.cell.array)      # found without being told
    assert r["atoms"] == ["Cl"] and r["framework_only"] and r["space_group"] == "Fm-3m" and "[Cl]" in describe(r)
    assert space_group_after(f, cell, s.numbers, s.get_scaled_positions(), s.cell.array, ["Na", "Cl"]) is None
    assert describe(None) == "?"


def test_first_frame_already_displaced(tmp_path):
    """Older runs saved their first frame after some steps: the POSCAR beside the trajectory is the structure they started from."""
    from ase.io import write
    s = bulk("NaCl", "rocksalt", a=5.6, cubic=True) * (2, 2, 2)
    hot = s.copy()
    hot.rattle(0.12, seed=1)
    args = hot.get_scaled_positions(wrap=False), hot.cell.array, s.numbers
    assert np.allclose(starting_structure(str(tmp_path), *args)[0], args[0])                         # no POSCAR: the first frame
    write(tmp_path / "POSCAR", s, format="vasp")
    x, cell = starting_structure(str(tmp_path), *args)
    f, h = _md(s)
    r = space_group_after(f, h, s.numbers, x, cell)
    assert r["start"] == r["space_group"] == "Fm-3m" and not r["changed"]
    write(tmp_path / "POSCAR", s[[*range(1, len(s)), 0]], format="vasp")                              # another atom order: not used
    assert np.allclose(starting_structure(str(tmp_path), *args)[0], args[0])


def test_many_equal_atoms_take_seconds():
    """A displaced crystal of one element kept spglib busy for more than half an hour at 0.5 A."""
    import time
    s = bulk("Li", "bcc", a=3.4, cubic=True) * (8, 8, 7)
    s.rattle(0.08, seed=0)
    t = time.time()
    assert best_group(s.get_scaled_positions(), s.cell.array, s.numbers, 0.06)["n_ops"] >= 1
    assert time.time() - t < 30


def test_same_phase_on_the_hull_is_flagged():
    s = lambda sg, n, start: {"space_group": sg, "number": n, "start": start, "atoms": ["O", "Ti"], "framework_only": False, "temperature_K": 600.0}
    c = {"Ti": 1 / 3, "O": 2 / 3}
    others = {"TiO2/a": (c, s("Pbcn", 60, "P2_1/c")), "TiO2/b": (c, s("C2/m", 12, "C2/m")), "TiO2/c": (c, None),
              "Ti3O5/d": ({"Ti": 3 / 8, "O": 5 / 8}, s("Pbcn", 60, "Pbcn"))}
    out = compare_space_groups("TiO2/t", c, s("Pbcn", 60, "Pbcn"), others)
    assert len(out) == 1 and "TiO2/a" in out[0] and "same phase" in out[0]
    assert compare_space_groups("TiO2/t", c, None, others) == []
    ions = {**s("Pbcn", 60, "P2_1/c"), "atoms": ["Ti"], "framework_only": True}                      # one of the two judged without its moving ions
    assert "the Ti framework of both" in compare_space_groups("TiO2/t", c, s("Pbcn", 60, "Pbcn"), {"TiO2/a": (c, ions)})[0]


def test_saved_with_the_run_and_on_the_hull(tmp_path, monkeypatch):
    """EMT: Cu MD -> symmetry.json next to the trajectory, cached, and in the result of the hull."""
    import json
    import os

    import heatup
    from ase.io import write
    from heatup import cfg
    from heatup.analyze.hull import assess_thermodynamic_stability
    from heatup.analyze.trajectory import run_symmetry
    monkeypatch.chdir(tmp_path)
    cfg.reset()
    try:
        cfg.calc.backend = "emt"
        cfg.phases.sources = ["database"]
        cfg.terms.vibrational = "h-ts"
        cfg.md.min_cell_A, cfg.md.min_cell_floor_A, cfg.md.n_steps, cfg.md.nblock, cfg.md.timestep_fs = 7.0, 7.0, 3000, 5, 2.0
        cfg.analysis.equil_ps = 1.0
        cfg.run.in_process = ["relax", "md"]
        cfg.plan.md_temperatures = [300]
        cfg.hull.temperatures = [0, 300, 600]
        for name, a in (("P6_3-mmc", bulk("Cu", "hcp", a=2.55, c=4.16)), ("P4-mmm", bulk("Cu", "fcc", a=3.6, cubic=True))):
            if name == "P4-mmm":
                a.set_cell([3.6, 3.6, 3.75], scale_atoms=True)               # relaxes to fcc
            os.makedirs(f"database/Cu/{name}")
            write(f"database/Cu/{name}/POSCAR", a, format="vasp")
            p = heatup.PhaseDir(f"database/Cu/{name}")
            heatup.run_step("relax", p.path)
            heatup.build_md_cell(p)
            heatup.run_step("md", p.path, temperature=300)
        t = heatup.PhaseDir("database/Cu/P4-mmm")
        r = run_symmetry(t, 300)
        assert r["space_group"] == "Fm-3m" and json.load(open("database/Cu/P4-mmm/md/300K/symmetry.json"))["number"] == 225
        h = assess_thermodynamic_stability(t, operating_T=300)
        assert h["available"], h["message"]
        assert h["space_group"]["space_group"] == "Fm-3m" and h["competitors"]["Cu/P6_3-mmc"]["space_group"]["number"] == 194
        assert "space groups after the NPT run" in h["message"] and not any("may be the same phase" in f for f in h["flags"])
        assert h["space_groups_per_T"][300] == {"Cu/P4-mmm": "Fm-3m", "Cu/P6_3-mmc": "P6_3/mmc"}
    finally:
        cfg.reset()
