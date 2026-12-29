"""Two programs that need the same MD run: one computes, the other waits and uses it."""
import os
import subprocess
import sys

import pytest

from heatup.core.config import cfg

SCRIPT = """
import sys, heatup
from heatup.core.config import cfg
cfg.calc.backend, cfg.calc.device, cfg.run.in_process = 'emt', 'cpu', ['relax', 'md']
cfg.md.n_steps, cfg.md.nblock, cfg.md.timestep_fs, cfg.md.min_cell_A, cfg.md.max_atoms = 1500, 5, 2.0, 12.0, 400
heatup.verbose()
sys.exit(0 if heatup.run_step('md', sys.argv[1], temperature=300.0) else 1)
"""


@pytest.mark.skipif(os.name == "nt", reason="fcntl")
def test_two_programs_do_not_write_the_same_run(tmp_path):
    from ase.build import bulk

    import heatup
    from heatup.compute.md import trajectory_frames
    from heatup.prepare import phases as ph
    try:
        cfg.calc.backend, cfg.calc.device, cfg.run.in_process = "emt", "cpu", ["relax"]
        d = ph.write_phase(str(tmp_path), "Cu", "x", bulk("Cu", "fcc", a=3.7))
        assert heatup.run_step("relax", d)
        root = os.path.dirname(os.path.dirname(os.path.abspath(heatup.__file__)))
        env = {**os.environ, "PYTHONPATH": root}
        two = [subprocess.Popen([sys.executable, "-c", SCRIPT, d], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(2)]
        out = [p.communicate(timeout=300)[0] for p in two]
        assert [p.returncode for p in two] == [0, 0], out
        assert sum("waiting for its result" in o for o in out) == 1 and sum("[cached]" in o for o in out) == 1, out
        assert trajectory_frames(os.path.join(d, "md", "300K", "output.traj")) == 301
    finally:
        cfg.reset()
