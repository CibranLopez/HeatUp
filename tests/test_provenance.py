"""Tests for provenance.py and for the meta blocks of the phonon-type result files.   pytest -q test_provenance.py"""
import json
import os

import pytest

from heatup.core import contributions as C, provenance as P


def test_every_kind_is_complete_and_the_vocabulary_is_closed():
    need = {"file", "family", "force_constants", "anharmonicity", "cell", "frequencies", "statistics", "thermal_expansion", "role"}
    for k, d in P.KINDS.items():
        assert need <= set(d), k
        assert d["file"].startswith(("phonons/", "ti/")), k
    assert {k: P.KINDS[k]["family"] for k in P.KINDS} == {
        "harmonic": "harmonic", "quasiharmonic": "quasi-harmonic", "anharmonic": "anharmonic",
        "perturbative": "perturbative anharmonic", "thermodynamic_integration": "thermodynamic integration"}
    for old, new in P.LEGACY_KINDS.items():                       # files of earlier versions are still classified
        assert new in P.KINDS and P.stamp(old)["kind"] == new
    with pytest.raises(KeyError):
        P.stamp("nonsense")


def test_fc3_is_neither_harmonic_nor_quasi_harmonic():
    f = P.KINDS["perturbative"]
    assert f["family"] == "perturbative anharmonic" and f["thermal_expansion"] is False
    assert "third order" in f["force_constants"] and "relaxed 0 K cell" in f["cell"]
    assert "not quasi-harmonic" in f["frequencies"] and "DIAGNOSTIC" in f["role"] and "never a gate" in f["role"]
    m = P.stamp("fc3", fc3_supercell=[2, 2, 2])                    # old name
    assert m["kind"] == "perturbative" and m["fc3_supercell"] == [2, 2, 2] and "heatup_version" in m


def test_registry_files_are_known_kinds(tmp_path):
    """Every result file a vibrational model needs is a known kind (its ``file``) or an MD run."""
    from heatup.core import ledger
    from heatup.core.layout import PhaseDir
    ph = PhaseDir(str(tmp_path / "M" / "x"))
    kind_files = {d["file"] for d in P.KINDS.values()}
    for m in C.TERMS["vibrational"].models:
        for step in m.steps:
            spec = ledger.STEPS[step]
            rel = os.path.relpath(os.path.join(spec.where(ph, 300.0), spec.outputs[0]), ph.path)
            assert rel.startswith("md" + os.sep) or rel in kind_files, (m.name, rel)
    assert {"harmonic", "quasiharmonic", "perturbative"} <= set(ledger.STEPS)


@pytest.mark.slow
def test_written_files_carry_their_classification(tmp_path):
    pytest.importorskip("phonopy")
    from ase.build import bulk
    import heatup
    from heatup.core.config import cfg
    from heatup.core.layout import PhaseDir, write_poscar
    from heatup.compute.static import run_relaxation
    from heatup.compute.harmonic import run_harmonic
    from heatup.compute.quasiharmonic import run_quasiharmonic
    heatup.reset()
    cfg.calc.backend = "emt"
    cfg.harmonic.supercell = (2, 2, 2)
    cfg.quasiharmonic.n_volumes = 5
    cfg.quasiharmonic.temperatures = [0, 300, 600]
    d = tmp_path / "Cu" / "fcc"
    d.mkdir(parents=True)
    write_poscar(str(d / "POSCAR"), bulk("Cu", "fcc", a=3.6))
    ph = PhaseDir(str(d))
    run_relaxation(ph, device="cpu")
    run_harmonic(ph, device="cpu")
    run_quasiharmonic(ph, device="cpu")
    ha = json.load(open(ph.join("phonons", "harmonic", "harmonic.json")))["meta"]
    qha = json.load(open(ph.join("phonons", "quasiharmonic", "quasiharmonic.json")))["meta"]
    assert ha["family"] == "harmonic" and ha["thermal_expansion"] is False and "0 K cell" in ha["cell"]
    assert qha["family"] == "quasi-harmonic" and qha["thermal_expansion"] is True and "implicit" in qha["anharmonicity"]
