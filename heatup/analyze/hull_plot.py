"""heatup.analyze.hull_plot
===========================
The convex hull with every phase in it, drawn for any number of elements (read-only - no calculation is triggered)::

    fig = plot_hull(hull_points(report))

* 2 elements: formation free energy against composition;
* 3 elements: the hull in 3D and its projection on the composition triangle;
* 4 or more:  the composition no longer fits on paper, so it is collapsed in two ways, side by side:
  - ALL phases on a triangle whose corners are groups of elements (similar electronegativity together, or ``corners=``);
    different compositions may coincide there, so no tie-lines are drawn;
  - an exact SECTION through the target, spanned by two or three stable phases: only the phases that lie in it, true positions
    (chosen to hold as many compositions as possible, or ``section=``).  Not every target has one.

The distance to the hull (colours, right panel, table) is always the one to the FULL hull of all elements, never to the hull of a
projection.  The right panel ranks the phases with the composition of the target.
"""
from __future__ import annotations

import logging
import os
import re
from itertools import combinations

import numpy as np

from heatup.analyze.gates import transition_verdict
from heatup.analyze.hull import _entry, space_group_at
from heatup.analyze.symmetry import describe
from heatup.analyze.thermo import free_energy, reference_energy
from heatup.analyze.trajectory import run_transition
from heatup.core import ledger
from heatup.core.layout import PhaseDir, composition, read_structure

BLUE, RED, GREY = "#2b5c8a", "#d55e00", "0.25"
KEPT = ("kept", "-")
MAX_COLOUR = 150.0            # meV/atom: end of the colour scale (phases above it get its last colour)
MAX_ROWS = 25                 # rows of the right panel


# =================================================================================================================
# data
# =================================================================================================================

def hull_points(report: dict, T: float | None = None):
    """DataFrame of the target and every competing phase of its verdict, at *T* (default: the operating temperature) and at 0 K."""
    import pandas as pd
    th = report.get("thermodynamic") or {}
    if not th.get("available"):
        raise ValueError(f"hull not evaluated: {th.get('message')}")
    T = float(report["operating_T_K"] if T is None else T)
    target = PhaseDir(report["phase_dir"])
    root = os.path.dirname(os.path.dirname(target.path))
    rows = []
    log = logging.getLogger("heatup")
    level = log.level
    log.setLevel(logging.ERROR)                                  # one "experimental" notice per phase otherwise
    try:
        for tag in [target.tag, *th["competitors"]]:
            p = PhaseDir(os.path.join(root, *tag.split("/")))
            h0, g = reference_energy(p), free_energy(p, np.array([T]), th["method"])
            runs = ledger.md_temperatures(p)
            m = run_transition(p, min(runs, key=lambda t: abs(t - T))) if runs else None
            sg = space_group_at(p, T) if runs else None
            rows.append({"phase": tag, "comp": composition(read_structure(p.contcar)), "H0": h0,
                         "G": float(g["G_eV_per_atom"][0]) if g.get("available") else h0,       # placeholder, as in the verdict
                         "MD structure": "-" if m is None else {"ok": "kept", "warn": "changed", "fail": "lost"}[transition_verdict(m)[0]],
                         "space group 0 K": sg["start"] if sg else "-", "space group T": describe(sg) if sg else "-"})
    finally:
        log.setLevel(level)
    return add_hull(pd.DataFrame(rows).set_index("phase"), target.tag, T, th["method"] or "static")


def add_hull(df, target: str, T: float, method: str = ""):
    """Formation energies and distances to the hull of ALL phases for a table with the columns ``comp`` ({element: fraction}), ``G``, ``H0``."""
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    df = df.copy()
    elements = sorted(set().union(*df["comp"]))
    X = np.array([[c.get(el, 0.0) for el in elements] for c in df["comp"]])
    for col, name in (("G", "T"), ("H0", "0 K")):
        e = df[col].to_numpy(float)
        ref = []
        for k, el in enumerate(elements):
            pure = X[:, k] > 1 - 1e-9
            if not pure.any():
                raise ValueError(f"no elemental reference for {el}")
            ref.append(e[pure].min())
        entries = [_entry(c, x, str(i)) for i, (c, x) in enumerate(zip(df["comp"], e))]
        pd_ = PhaseDiagram(entries)
        df[f"E_form {name}"] = e - X @ np.array(ref)
        df[f"above hull {name} (meV)"] = [1e3 * max(0.0, float(pd_.get_e_above_hull(x, allow_negative=True))) for x in entries]
        if name == "T":
            stable = {int(x.name) for x in pd_.stable_entries}
            facets = [[int(pd_.qhull_entries[i].name) for i in f] for f in pd_.facets] if len(elements) > 1 else []
            hull_e = lambda x: pd_.get_hull_energy_per_atom(_entry(dict(zip(elements, map(float, x))), 0.0, "").composition)      # noqa: E731
    df["on hull"] = [i in stable for i in range(len(df))]
    df.attrs.update(elements=elements, target=target, T=T, method=method, hull=_Hull(X, facets, hull_e))
    return df


class _Hull:
    """Geometry behind the table: composition matrix, facets of the hull at T (row numbers), energy of the hull at a composition."""

    def __init__(self, X, facets, energy):
        self.X, self.facets, self.energy = X, facets, energy
        self.edges = sorted({tuple(sorted(p)) for f in facets for p in combinations(f, 2)})

    def __deepcopy__(self, memo):
        return self


# =================================================================================================================
# fewer dimensions
# =================================================================================================================

def _groups(elements):
    """All ways to split *elements* into three non-empty groups."""
    def place(rest, groups):
        if not rest:
            if len(groups) == 3:
                yield [list(g) for g in groups]
            return
        for i in range(len(groups)):
            yield from place(rest[1:], groups[:i] + [groups[i] + [rest[0]]] + groups[i + 1:])
        if len(groups) < 3:
            yield from place(rest[1:], groups + [[rest[0]]])
    yield from place(list(elements), [])


def merge_corners(elements, corners=None) -> list[list[str]]:
    """Three groups of elements: *corners* (``["Li", "Ge+P", "S"]``) or, by default, the split with the most similar electronegativities."""
    if corners is not None:
        out = [c.split("+") for c in corners]
        if len(out) != 3 or sorted(sum(out, [])) != sorted(elements):
            raise ValueError(f"corners must be three groups that hold each of {', '.join(elements)} once, got {corners}")
        return out
    from pymatgen.core import Element
    chi = {el: (Element(el).X if Element(el).X == Element(el).X else 0.0) for el in elements}
    best = min(_groups(elements), key=lambda gs: sum((chi[a] - chi[b]) ** 2 for g in gs for a, b in combinations(g, 2)))
    return sorted((sorted(g, key=chi.get) for g in best), key=lambda g: np.mean([chi[e] for e in g]))


def _coordinates(X, V):
    """``(weights, inside)``: X = weights @ V with weights >= 0?  V: k compositions (rows)."""
    w = X @ np.linalg.pinv(V)
    return w, (np.abs(w @ V - X).max(axis=1) < 1e-4) & (w.min(axis=1) > -1e-4)


def find_section(df, section=None) -> list[int] | None:
    """Row numbers of the 2 or 3 stable phases that span the section (see the module docstring); None if there is none."""
    X, t = df.attrs["hull"].X, list(df.index).index(df.attrs["target"])
    if section is not None:
        rows = [list(df.index).index(s) for s in section]
        if len(rows) not in (2, 3) or np.linalg.matrix_rank(X[rows], tol=1e-4) < len(rows):
            raise ValueError("a section needs 2 or 3 phases of independent composition")
        if not _coordinates(X[[t]], X[rows])[1][0]:
            raise ValueError(f"{df.attrs['target']} does not lie between {', '.join(section)}")
        return rows
    ends = [i for i in np.flatnonzero(df["on hull"]) if np.abs(X[i] - X[t]).max() > 1e-6]
    distinct = np.unique(X.round(5), axis=0, return_index=True)[1]
    best = None
    for k in (2, 3):
        for rows in combinations(ends, k):
            V = X[list(rows)]
            if np.linalg.matrix_rank(V, tol=1e-4) < k or not _coordinates(X[[t]], V)[1][0]:
                continue
            key = (int(_coordinates(X[distinct], V)[1].sum()), -k, -int((V > 1e-6).sum()))
            if best is None or key > best[0]:
                best = (key, list(rows))
    return best and [int(i) for i in best[1]]


# =================================================================================================================
# drawing
# =================================================================================================================

def _tex(s: str) -> str:
    return re.sub(r"(?<=[A-Za-z)])(\d+\.?\d*)", r"$_{\1}$", s)


def _formula(x, elements) -> str:
    from pymatgen.core import Composition
    f = Composition(dict(zip(elements, map(float, x)))).get_integer_formula_and_factor(max_denominator=200)[0]
    return _tex(f) if (np.asarray(x) > 1e-9).sum() > 1 else elements[int(np.argmax(x))]


def _order(df, rows):
    """Lowest energy last, so that it is drawn on top; the target after all."""
    e = df["above hull T (meV)"].to_numpy()
    t = list(df.index).index(df.attrs["target"])
    return sorted((i for i in rows if i != t), key=lambda i: -e[i]) + ([t] if t in rows else [])


def _dots(ax, df, rows, pos, colour=None, size=36):
    """One marker per phase: open = it did not keep its structure in the MD; diamond = target.  *colour*: function of meV/atom."""
    for z, i in enumerate(_order(df, rows)):
        is_t = df.index[i] == df.attrs["target"]
        c = RED if is_t else BLUE if colour is None else colour(df["above hull T (meV)"].iloc[i])
        ax.scatter(*pos[i], s=size * (1.9 if is_t else 1), marker="D" if is_t else "o", zorder=4 + z / 1000,
                   facecolor=[c] if df["MD structure"].iloc[i] in KEPT else "white", edgecolor=[c] if colour is None or is_t else "0.3" if
                   df["MD structure"].iloc[i] in KEPT else [c], linewidth=0.6 if colour is not None and not is_t and df["MD structure"].iloc[i] in KEPT else 1.5)


def _binary(ax, df):
    A, B = df.attrs["elements"]
    x, y = df.attrs["hull"].X[:, 1], df["E_form T"].to_numpy()
    v = sorted(np.flatnonzero(df["on hull"]), key=lambda i: x[i])
    ax.plot(x[v], y[v], "-", color=GREY, lw=1.6, zorder=2)
    ax.axhline(0, color="0.8", lw=0.8, zorder=1)
    _dots(ax, df, range(len(df)), np.c_[x, y])
    for i in v:
        off, ha = ((10, 6), "left") if x[i] < 1e-9 else ((-10, 6), "right") if x[i] > 1 - 1e-9 else ((0, -16), "center")
        ax.annotate(df.index[i], (x[i], y[i]), xytext=off, textcoords="offset points", ha=ha, fontsize=9)
    ax.margins(x=0.05, y=0.09)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xlabel=f"atomic fraction of {B} in {A}-{B}", ylabel="formation free energy (eV/atom)", title="convex hull")


_CORNER = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])


def _triangle(ax, df, weights, rows, names, title, edges, colour, label=True):
    """Phases *rows* on a triangle with corners *names*; ``weights``: their barycentric coordinates (all phases)."""
    P = weights @ _CORNER
    ax.plot(*_CORNER[[0, 1, 2, 0]].T, color="0.6", lw=1, zorder=1)
    for a, b in edges:
        ax.plot(*P[[a, b]].T, color=GREY, lw=0.9, alpha=0.75, zorder=2)
    _dots(ax, df, rows, P, colour, size=40)
    for c, n, (dx, dy, ha, va) in zip(_CORNER, names, ((-6, -8, "center", "top"), (6, -8, "center", "top"), (0, 9, "center", "bottom"))):
        ax.annotate(n, c, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=11, fontweight="bold")
    t = list(df.index).index(df.attrs["target"])
    done = [c for c in _CORNER]
    for i in [t, *(i for i in np.flatnonzero(df["on hull"]) if i in set(rows))] if label else [t]:
        if any(np.hypot(*(P[i] - q)) < 0.07 for q in done):
            continue
        done.append(P[i])
        side = 1 if P[i][0] >= 0.5 else -1
        ax.annotate(_formula(df.attrs["hull"].X[i], df.attrs["elements"]), P[i], xytext=(9 * side, 3), textcoords="offset points", ha="left" if side > 0 else "right",
                    fontsize=9, color=RED if i == t else "black", fontweight="bold" if i == t else None, zorder=3.5,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    ax.set_aspect("equal")
    ax.set(xlim=(-0.14, 1.14), ylim=(-0.12, 1.0), title=title)
    ax.axis("off")


def _surface(ax, df):
    """The hull of a ternary in 3D: composition triangle at the base, formation free energy upwards."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    P, z = df.attrs["hull"].X @ _CORNER, df["E_form T"].to_numpy()
    Q = np.c_[P, z]
    facets = [f for f in df.attrs["hull"].facets if np.linalg.matrix_rank(df.attrs["hull"].X[f], tol=1e-6) == 3]
    ax.add_collection3d(Poly3DCollection([Q[f] for f in facets], facecolor="#9db8d2", edgecolor=GREY, linewidth=0.9, alpha=0.35))
    ax.plot(*_CORNER[[0, 1, 2, 0]].T, np.zeros(4), color="0.6", lw=1)
    _dots(ax, df, range(len(df)), Q, size=26)
    top = max(0.0, z.max())
    for c, n in zip(_CORNER, df.attrs["elements"]):
        ax.text(*(c + 0.17 * (c - _CORNER.mean(axis=0))), 0, n, fontsize=11, fontweight="bold", ha="center")
    ax.set(xticks=[], yticks=[], zlim=(z.min() * 1.05, top + 0.05 * (top - z.min())), title="convex hull in 3D")
    ax.set_zlabel("formation free energy (eV/atom)", labelpad=8)
    for axis in (ax.xaxis, ax.yaxis):
        axis.pane.set_visible(False)
        axis.line.set_visible(False)
    ax.view_init(elev=18, azim=-62)
    ax.set_box_aspect((1, 0.87, 0.95), zoom=1.05)


def _line_section(ax, df, ends):
    """Section between two stable phases: free energy relative to a mixture of the two, with the full hull along the line."""
    X, el = df.attrs["hull"].X, df.attrs["elements"]
    w, inside = _coordinates(X, X[ends])
    g = df["G"].to_numpy()
    s = np.linspace(0, 1, 201)
    curve = [1e3 * (df.attrs["hull"].energy((1 - u) * X[ends[0]] + u * X[ends[1]]) - (1 - u) * g[ends[0]] - u * g[ends[1]]) for u in s]
    ax.plot(s, curve, color=GREY, lw=1.6, zorder=2)
    ax.axhline(0, color="0.8", lw=0.8, zorder=1)
    rows = np.flatnonzero(inside)
    y = 1e3 * (g - w @ g[ends])
    _dots(ax, df, rows, np.c_[w[:, 1], y])
    ax.margins(x=0.05, y=0.1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], [_formula(X[ends[0]], el), "0.25", "0.5", "0.75", _formula(X[ends[1]], el)])
    ax.set(xlabel="atomic fraction along the section", ylabel="free energy relative to the end members (meV/atom)",
           title=f"exact section through the target: {len(rows)} phases")


def _ranking(ax, df, rows):
    same = df.iloc[rows].sort_values("above hull T (meV)")
    keep = same.head(MAX_ROWS)
    if df.attrs["target"] not in keep.index:
        import pandas as pd
        keep = pd.concat([keep.head(MAX_ROWS - 1), same.loc[[df.attrs["target"]]]])
    keep = keep[::-1]
    y = np.arange(len(keep))
    ax.axvline(0, color=GREY, lw=1.6, zorder=2)
    ax.hlines(y, 0, keep["above hull T (meV)"], color="0.85", lw=1, zorder=1)
    ax.scatter(keep["above hull 0 K (meV)"], y, marker="|", s=90, color="0.5", linewidth=1.6, zorder=2)
    where = {tag: (d, i) for i, (tag, d) in enumerate(keep["above hull T (meV)"].items())}
    _dots(ax, df, [list(df.index).index(tag) for tag in keep.index], {list(df.index).index(k): v for k, v in where.items()}, size=45)
    ax.set_yticks(y, [f"{tag}  ({g})" if g not in ("-", "?") else tag for tag, g in zip(keep.index, keep["space group T"])]
                  if "space group T" in keep else keep.index)
    ax.get_yticklabels()[list(keep.index).index(df.attrs["target"])].set(color=RED, fontweight="bold")
    ax.margins(x=0.06)
    ax.set_ylim(-0.6, len(keep) - 0.4)
    ax.spines[["top", "right"]].set_visible(False)
    more = f" ({len(same) - len(keep)} more in the table)" if len(same) > len(keep) else ""
    ax.set(xlabel="energy above the hull (meV/atom)", title="phases with the composition of the target" + more)


def plot_hull(df, corners=None, section=None):
    """Figure of :func:`hull_points`; the panels follow from the number of elements.  ``corners``, ``section``: four or more elements only."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    X, el, target = df.attrs["hull"].X, df.attrs["elements"], df.attrs["target"]
    n, t = len(el), list(df.index).index(target)
    same = np.flatnonzero(np.abs(X - X[t]).max(axis=1) < 1e-6)
    everything = range(len(df))
    ends = find_section(df, section) if n > 3 else None
    panels = {1: [], 2: ["binary"], 3: ["surface", "triangle"]}.get(n, ["merged"] + (["section"] if ends else []))
    if len(same) > 1 or n == 1:
        panels.append("ranking")
    height = max(5.8 if n > 2 else 4.8, 1.6 + 0.27 * min(len(same), MAX_ROWS) if "ranking" in panels else 0)
    fig = plt.figure(figsize=({1: 7, 2: 12, 3: 17}[len(panels)], height), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.08)
    top = min(MAX_COLOUR, max(25.0, float(df["above hull T (meV)"].max())))
    sm = ScalarMappable(Normalize(0, top), plt.cm.viridis)
    coloured, colour = [], sm.to_rgba
    for k, name in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), k + 1, **({"projection": "3d"} if name == "surface" else {}))
        if name == "binary":
            _binary(ax, df)
        elif name == "surface":
            _surface(ax, df)
        elif name == "triangle":
            _triangle(ax, df, X, everything, el, "tie-lines and distance to the hull", df.attrs["hull"].edges, colour)
            coloured.append(ax)
        elif name == "merged":
            groups = merge_corners(el, corners)
            w = np.stack([X[:, [el.index(e) for e in g]].sum(axis=1) for g in groups], axis=1)
            _triangle(ax, df, w, everything, ["+".join(g) for g in groups], f"all {len(df)} phases, elements merged to three corners", [], colour)
            coloured.append(ax)
        elif name == "section" and len(ends) == 2:
            _line_section(ax, df, ends)
        elif name == "section":
            w, inside = _coordinates(X, X[ends])
            _triangle(ax, df, w, np.flatnonzero(inside), [_formula(X[i], el) for i in ends], f"exact section through the target: {inside.sum()} phases",
                      [e for e in df.attrs["hull"].edges if inside[list(e)].all()], colour)
            coloured.append(ax)
        elif name == "ranking":
            _ranking(ax, df, same)
    if coloured:
        fig.colorbar(sm, ax=coloured, orientation="vertical", shrink=0.6, pad=0.01, extend="max" if df["above hull T (meV)"].max() > top else "neither",
                     label="energy above the full hull (meV/atom)")
    L = plt.Line2D
    dot = dict(ls="", marker="o", mec=BLUE, mew=1.3)
    handles = [L([], [], color=GREY, lw=1.4, label="hull / tie-line")] if panels != ["ranking"] else []
    handles += [L([], [], ls="", marker="D", color=RED, label=f"target {target}"), L([], [], mfc=BLUE, label="competing phase", **dot),
                L([], [], mfc="white", label="did not keep its structure in the MD", **dot)]
    if "ranking" in panels:
        handles.append(L([], [], ls="", marker="|", ms=9, mew=1.6, color="0.5", label="0 K, relaxed (right panel)"))
    fig.legend(handles=handles, loc="outside lower center", ncols=5 if len(panels) > 1 else 2, frameon=False, fontsize=9)
    d = df.loc[target, "above hull T (meV)"]
    fig.suptitle(f"{'-'.join(el)} at {df.attrs['T']:g} K ({df.attrs['method'].upper()}), {len(df)} phases: "
                 f"{target} {'on the hull' if d < 0.05 else f'{d:.1f} meV/atom above the hull'}", fontsize=12)
    return fig


def hull_table(df):
    """Every phase, by composition and distance to the hull."""
    out = df.copy()
    out.insert(0, "elements", ["-".join(sorted(c)) for c in df["comp"]])
    out["n"] = df["comp"].map(len)
    return out.sort_values(["n", "elements", "above hull T (meV)"])[["above hull T (meV)", "above hull 0 K (meV)", "E_form T", "MD structure",
                                                                                *[c for c in ("space group 0 K", "space group T") if c in out]]].round(3)
