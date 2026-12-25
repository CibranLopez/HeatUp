"""heatup.compute.md
====================
Molecular dynamics with the interatomic potential (step ``md``).  Classical MD on an MLIP potential-energy
surface (v0.2 called it "AIMD", hence the old ``aimd/`` directory).

Layout::

    md/POSCAR, md/cell.json          supercell built from relaxation/CONTCAR
    md/<T>K/output.traj              frames every ``md.nblock`` steps (positions, cell, **momenta**, energy, stress)
    md/<T>K/md.json                  parameters - written LAST: its presence means the run is complete
    md/<T>K/POSCAR                   the supercell this run starts from (written by notebook 1)
    md/<T>K/step_md.json

The run **resumes** after a wall-time kill (HPC) from the last stored frame (``resume.json`` holds the settings it
started with; a different configuration restarts from scratch).  A finished run is continued with :func:`extend_md`.  Any restart from scratch (forced,
or the manifest is stale) removes ``output.traj`` *and* ``md.json`` *and* the analysis results derived from them, so
a half-written new trajectory is never mistaken for a finished one.

Barostat mass: ``pfactor = ptime^2 * B`` with the real bulk modulus B (from ``elastic.json`` when available, so run
``elastic`` before ``md``: ``run_plan`` keeps that order).  Momenta are written to the trajectory and used by the VDOS; ``nblock`` = 5 gives
a Nyquist of 413 meV; reproducible seed; centre-of-mass momentum removed; the ``bool * NoneType`` NPT blow-up is
reported as a diverged barostat.
"""

from __future__ import annotations

import logging
import os
import time

import numpy as np
from ase import units
from ase.io import read as ase_read
from ase.io.trajectory import Trajectory
try:                                    # ASE >= 3.23 renamed the class
    from ase.md.melchionna import MelchionnaNPT as NPT
except ImportError:                     # pragma: no cover
    from ase.md.npt import NPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from heatup.compute.calculator import build_calculator, calculator_label, release_calculator
from heatup.core import ledger
from heatup.core.config import cfg
from heatup.core.layout import PhaseDir, read_json, trajectory_frames, write_json
from heatup.prepare.export import build_md_cell

log = logging.getLogger("heatup")




def barostat_bulk_modulus(phase: PhaseDir) -> float:
    el = read_json(phase.elastic_json)
    if el:
        return float(el["moduli"]["bulk_hill_GPa"])
    return cfg.md.default_bulk_modulus_GPa


#: options that size a NEW run: a finished one goes on in the cell of its own last frame
_NOT_DYNAMICS = {"md.n_steps", "md.max_atoms", "md.min_cell_A"}


def _same_run(a: dict | None, b: dict) -> bool:
    """Do two ``resume.json`` keys describe the same dynamics?  The length does not matter: a longer run is the same run, continued."""
    strip = lambda k: {**(k or {}), "fingerprint": {o: v for o, v in ((k or {}).get("fingerprint") or {}).items() if o != "md.n_steps"}}  # noqa: E731
    return strip(a) == strip(b)


def extend_md(phase_dir, temperature: float) -> bool:
    """Make a FINISHED run ready to be continued: the next ``run_md`` with a larger ``md.n_steps`` starts from its last frame instead of from
    scratch.  ``False`` (and nothing changes) if the run does not exist or was made with other settings than the current ones."""
    phase = PhaseDir.of(phase_dir)
    sim = phase.md_run(temperature)
    traj, info = os.path.join(sim, "output.traj"), os.path.join(sim, "md.json")
    if not (os.path.exists(traj) and os.path.exists(info)) or os.path.islink(traj):
        return False
    if ledger.read_manifest(phase, "md", temperature) is None or set(ledger.diff(phase, "md", temperature)) - _NOT_DYNAMICS:
        return False
    write_json(os.path.join(sim, "resume.json"), {"fingerprint": ledger.fingerprint("md", phase.material), "contcar": ledger.file_hash(phase.contcar)})
    ledger._update(phase, "md", temperature, result=None)
    os.remove(info)
    os.replace(traj, traj + ".part")
    return True


def run_md(phase_dir, device: str = "cpu", force: bool = False, temperature: float = 300.0) -> None:
    phase = PhaseDir.of(phase_dir)
    m = cfg.md
    sim = phase.md_run(temperature)
    traj_path = os.path.join(sim, "output.traj")                 # exists only for a COMPLETE run (so other code may rely on that)
    work_path = traj_path + ".part"                              # frames are written here while the run is going
    expected = m.n_steps // m.nblock + 1

    if (not force and os.path.exists(os.path.join(sim, "md.json")) and trajectory_frames(traj_path) >= expected
            and ledger.is_fresh(phase, "md", temperature)):
        log.info("[cached] %s/md/%dK (up to date, not recomputed)", phase.tag, temperature)
        return
    if (not force and os.path.exists(os.path.join(sim, "md.json")) and os.path.exists(traj_path)
            and ledger.read_manifest(phase, "md", temperature) is None):
        # finished, but not recorded by HeatUp (another code, or adopted from an older database): the ledger calls it "external"
        # and accepts it.  It must not be judged stale here - restarting DELETES the trajectory
        log.info("[external] %s/md/%dK: finished run without a HeatUp record, kept as it is (force=True recomputes it)", phase.tag, temperature)
        return
    if not phase.has_relaxation():
        raise FileNotFoundError(f"{phase.tag}: converged relaxation required first")
    if m.ensemble.upper() not in ("NPT", "NVT"):
        raise ValueError(f"md.ensemble must be NPT or NVT, got {m.ensemble!r}")

    os.makedirs(sim, exist_ok=True)
    key = {"fingerprint": ledger.fingerprint("md", phase.material), "contcar": ledger.file_hash(phase.contcar)}
    key_file = os.path.join(sim, "resume.json")
    if os.path.exists(traj_path) and not os.path.exists(os.path.join(sim, "md.json")) and not os.path.exists(work_path):
        os.replace(traj_path, work_path)     # a partial trajectory written under the old convention: adopt it as the partial one
    if os.path.exists(traj_path) or os.path.exists(work_path):
        # a finished run is judged by its manifest; an interrupted one by the key written when it started
        stale = (not ledger.is_fresh(phase, "md", temperature) if ledger.read_manifest(phase, "md", temperature)
                 else not _same_run(read_json(key_file), key))
    else:
        stale = False
    if force or stale:                       # restart from scratch: nothing derived from the old run may survive
        derived = [os.path.join(sim, f) for f in ("output.traj", "output.traj.part", "md.json")]
        for s in ledger.ANALYSIS_STEPS:                   # analysis results live in their own folders (vdos -> phonons/anharmonic)
            derived.append(os.path.join(ledger.STEPS[s].where(phase, temperature), ledger.STEPS[s].outputs[0]))
        derived.append(os.path.join(phase.anharmonic_run(temperature), "vdos.png"))
        for p in derived:
            if os.path.exists(p):
                os.remove(p)
    elif os.path.exists(os.path.join(sim, "md.json")):       # resume of a run that was extended/interrupted
        os.remove(os.path.join(sim, "md.json"))

    write_json(key_file, key)
    B = barostat_bulk_modulus(phase)
    done_frames = trajectory_frames(work_path) if os.path.exists(work_path) else 0
    steps_left = m.n_steps
    if done_frames > 1:
        steps_left = max(0, m.n_steps - (done_frames - 1) * m.nblock)
        atoms = ase_read(work_path, index=-1)
        resumed = True
        log.info("Resuming %s %dK from frame %d (%d steps left)", phase.tag, temperature,
                 done_frames, steps_left)
    else:
        atoms = build_md_cell(phase, force=force or stale).copy()
        resumed = False

    calc = build_calculator(device, material=phase.material, dtype=m.dtype)
    atoms.calc = calc
    t0 = time.time()
    try:
        # fail early (and retryably) if the device cannot evaluate what the ensemble needs
        atoms.get_forces()
        if m.ensemble.upper() == "NPT":
            atoms.get_stress()
        if not resumed:
            rng = np.random.default_rng(m.seed)
            MaxwellBoltzmannDistribution(atoms, temperature_K=2.0 * temperature, rng=rng)
            Stationary(atoms)
        dt = m.timestep_fs * units.fs
        kw = dict(temperature_K=temperature, ttime=m.ttime_fs * units.fs)
        if m.ensemble.upper() == "NPT":
            kw.update(externalstress=m.pressure_GPa * units.GPa,
                      pfactor=(m.ptime_fs * units.fs) ** 2 * B * units.GPa)
        else:
            kw.update(pfactor=None)
        dyn = NPT(atoms, timestep=dt, logfile=os.path.join(sim, f"{m.ensemble.lower()}.log"), **kw)
        traj = Trajectory(work_path, "a" if resumed else "w", atoms,
                          properties=["energy", "stress"])
        skip_first = [resumed]               # ASE calls its observers at the first step: on a resume that would write the last stored frame twice

        def write_frame() -> None:
            if skip_first[0]:
                skip_first[0] = False
                return
            traj.write()

        dyn.attach(write_frame, interval=m.nblock)
        log.info("%s MD %s %g K: %d steps x %g fs (%.1f ps), nblock=%d, B=%.0f GPa, %d atoms, %s",
                 m.ensemble, phase.tag, temperature, steps_left, m.timestep_fs,
                 steps_left * m.timestep_fs / 1e3, m.nblock, B, len(atoms),
                 calculator_label(phase.material, dtype=m.dtype))
        try:
            dyn.run(steps_left)
        except TypeError as exc:
            if "NoneType" in str(exc):
                raise RuntimeError("NPT barostat diverged (cell determinant -> 0); check the "
                                   "structure / lower md.timestep_fs / raise md.ptime_fs") from exc
            raise
        finally:
            traj.close()
    finally:
        atoms.calc = None
        release_calculator(calc)

    os.replace(work_path, traj_path)         # complete: only now does output.traj exist
    write_json(os.path.join(sim, "md.json"), {
        "temperature_K": temperature, "ensemble": m.ensemble, "timestep_fs": m.timestep_fs,
        "n_steps": max(m.n_steps, (done_frames - 1) * m.nblock), "nblock": m.nblock, "frame_dt_fs": m.timestep_fs * m.nblock,
        "bulk_modulus_GPa": B, "n_atoms": len(atoms),
        "resumed": resumed, "wall_s": time.time() - t0,
        "calculator": calculator_label(phase.material, dtype=m.dtype), "seed": m.seed,
    })
    ledger.record(phase, "md", temperature)
    if os.path.exists(key_file):
        os.remove(key_file)
