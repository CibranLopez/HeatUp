"""Structural-transition check (heatup.analyze.trajectory): synthetic structures with known answers."""
import numpy as np
import pytest


def test_symmetry_break_uses_the_starting_cell():
    """A polar shift in a slightly strained averaged cell must be seen; a rigid shift and thermal strain must not."""
    from ase.build import bulk
    from heatup.analyze.trajectory import symmetry_break
    a = bulk("ZnS", "zincblende", a=5.4, cubic=True).repeat((2, 2, 2))
    f, num, h0 = a.get_scaled_positions(), a.numbers, a.cell.array
    h = h0 @ (np.eye(3) + 0.004 * np.array([[1, 1, 0], [1, -1, 2], [0, 2, 1]]))
    amp, n = symmetry_break(f + 0.013, f, h, num, cell_ref=h0)
    assert n == 96 * 8 and amp < 1e-6
    polar = f + np.where(num == 30, 1.0, 0.0)[:, None] * np.array([0.0, 0.0, 0.2 / h[2, 2]])
    assert symmetry_break(polar, f, h, num, cell_ref=h0)[0] == pytest.approx(0.2, rel=0.02)
    assert symmetry_break(polar, f, h, num)[0] < 0.05                          # the averaged cell hides it (the old behaviour)
