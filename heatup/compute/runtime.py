"""heatup.compute.runtime
=========================
Execution of ONE step in a CUDA-isolated subprocess, with a run marker.

The steps themselves are listed once, in :data:`heatup.core.ledger.STEPS`.  Every compute step is a plain function
``fn(phase_dir, device, force, **kw)`` that **raises** on failure.  :func:`run_step` executes it

* in a child process (default; the OS then reclaims all CUDA memory - del / gc / empty_cache do not), forwarding the
  whole configuration as one JSON env var;
* inside :func:`heatup.core.ledger.tracking`, so the ``run`` section of ``step_<step>.json`` always says running / done / failed (+ error);
  when the child dies without writing it (OOM kill) the parent records the failure;
* retrying on CPU when the child exits with :data:`EXIT_RETRY_CPU` (75, a *known* CUDA runtime failure) - and
  **only** then (v0.2 retried on CPU after *any* non-zero exit, re-running genuine bugs before reporting them).

Child entry point: ``python -m heatup.compute.runtime <step> <phase_dir> [--device D] [--force] [--kwargs JSON]``
(``heatup.compute`` is imported lazily by ``heatup/__init__``, so ``-m`` does not re-execute this module).
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import subprocess
import sys
import traceback
from contextlib import contextmanager
from typing import Any

try:
    import fcntl
except ImportError:                                          # Windows
    fcntl = None

import heatup
from heatup.compute.calculator import resolve_device
from heatup.core import config, ledger
from heatup.core.layout import PhaseDir

log = logging.getLogger("heatup")

EXIT_OK, EXIT_FAIL, EXIT_RETRY_CPU = 0, 1, 75


def is_retryable_cuda_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "global alloc not supported yet" in msg
        or "nvml_success" in msg
        or "cudacachingallocator" in msg
        or ("cuda" in msg and "out of memory" in msg)
        or "cudaerrormemoryallocation" in msg
        or ("cuda" in msg and "no kernel image" in msg)
    )


def _resolve(step: str):
    spec = ledger.STEPS[step]
    if spec.tier >= 3:
        raise ValueError(f"{step!r} is an analysis step (notebook 3), not a compute step")
    mod, fn = spec.func.split(":")
    return getattr(importlib.import_module(mod), fn)


@contextmanager
def _alone(step: str, phase: PhaseDir, T):
    """Only one program at a time computes a step of a phase; a second one waits, and then finds the result.  26 Dec 2026: two programs ran the
    same MD of AgSI and wrote into one trajectory.  The lock belongs to the process, so it disappears with it, also when it is killed."""
    if fcntl is None:                                        # Windows: no lock, as before
        yield
        return
    folder = ledger.STEPS[step].where(phase, T)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f".{step}.lock"), "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            log.warning("[%s:%s%s] another program is computing it: waiting for its result", phase.tag, step, f" {T:g} K" if T else "")
            fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def _call(step: str, phase: PhaseDir, device: str, force: bool, kwargs: dict) -> None:
    with _alone(step, phase, kwargs.get("temperature")), ledger.tracking(phase, step, kwargs.get("temperature")):
        _resolve(step)(phase, device=device, force=force, **kwargs)


def _python() -> str:
    return os.environ.get("HEATUP_PYTHON", sys.executable)


def _child_env(material: str | None) -> dict[str, str]:
    env = os.environ.copy()
    root = os.path.dirname(os.path.dirname(os.path.abspath(heatup.__file__)))      # folder that contains ``heatup/``
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update(config.to_env(material))
    return env


def run_step(step: str, phase_dir: "str | PhaseDir", device: str | None = None,
             force: bool | None = None, isolated: bool | None = None, **kwargs: Any) -> bool:
    """Run one step; returns True on success. Never raises for compute errors.

    ``isolated=None``: in a child process unless ``cfg.run.in_process`` lists the step.

    ``force=None`` -> the step is recomputed if it is listed in ``cfg.run.force`` (or "all");
    ``True``/``False`` override the config for this call.  Per-temperature steps (``md``) take ``temperature=``.
    """
    phase = PhaseDir.of(phase_dir)
    force = config.forced(step, force)
    device = resolve_device(device)
    tag = f"{phase.tag}:{step}"
    T = kwargs.get("temperature")

    if isolated is None:
        isolated = step not in config.cfg.run.in_process
    if not isolated:
        try:
            _call(step, phase, device, force, kwargs)
            return True
        except Exception as exc:  # noqa: BLE001
            if device.startswith("cuda") and is_retryable_cuda_error(exc):
                log.warning("[%s] CUDA failure (%s) - retrying on CPU", tag, exc)
                try:
                    _call(step, phase, "cpu", True, kwargs)
                    return True
                except Exception as exc2:  # noqa: BLE001
                    log.error("[%s] failed: %s", tag, exc2)
                    log.debug(traceback.format_exc())
                    return False
            log.error("[%s] failed: %s", tag, exc)
            log.debug(traceback.format_exc())
            return False

    def _spawn(dev: str, frc: bool) -> int:
        cmd = [_python(), "-m", "heatup.compute.runtime", step, phase.path, "--device", dev,
               "--kwargs", json.dumps(kwargs)]
        if frc:
            cmd.append("--force")
        return subprocess.run(cmd, env=_child_env(phase.material), check=False).returncode

    rc = _spawn(device, force)
    if rc == EXIT_RETRY_CPU and device.startswith("cuda"):
        log.warning("[%s] CUDA runtime failure - retrying on CPU", tag)
        rc = _spawn("cpu", True)
    if rc != EXIT_OK:
        log.error("[%s] subprocess exited with code %d", tag, rc)
        m = ledger.read_mark(phase, step, T)
        if not m or m.get("state") != "failed":          # the child died before it could say so (OOM kill, import error)
            ledger.mark(phase, step, T, "failed", error=f"subprocess exited with code {rc} (see the log)")
    return rc == EXIT_OK


def main(argv: list[str] | None = None) -> int:
    config.load_from_env()
    heatup.verbose()
    ap = argparse.ArgumentParser(prog="heatup.compute.runtime")
    ap.add_argument("step", choices=sorted(n for n in ledger.STEPS if ledger.STEPS[n].tier < 3))
    ap.add_argument("phase_dir")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--kwargs", default="{}")
    a = ap.parse_args(argv)
    try:
        _call(a.step, PhaseDir(a.phase_dir), a.device, a.force, json.loads(a.kwargs))
        return EXIT_OK
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        if a.device.startswith("cuda") and is_retryable_cuda_error(exc):
            return EXIT_RETRY_CPU
        return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
