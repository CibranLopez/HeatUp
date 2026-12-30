# HeatUp 0.3

Automatic, temperature-aware stability assessment of a crystal with a machine-learning potential
(MACE-MP by default), plus an optional generative front end for new candidate structures.

| gate | question | evidence |
|---|---|---|
| **1** mechanical | positive-definite stiffness matrix (Born-Huang)? | relaxed-ion elastic tensor (Voigt/Reuss/Hill moduli) |
| **0** structural transition | did the structure stay in its basin? | block-averaged positions, cell strain, symmetry breaking in the MD |
| **2** vibrational | soft modes? | MD VDOS (momenta VACF) and harmonic phonons |
| *space group after the NPT run* | what has each phase become at T? | time-averaged structure, tolerance from the run's own noise (`md/<T>K/symmetry.json`); listed for the target and every competitor on the hull and in `hull_table`, flagged when two phases have become the same. Information only |
| **3** thermodynamic | above the T-dependent convex hull? | G(T) = H0 + F_vib + F_el + F_mag + F_conf, the *same* method for every phase |

Compute order is cheapest-first (`relax -> elastic -> [1] -> phonons -> MD -> [0][2] -> hull -> [3]`);
a failed gate stops the funnel. Verdicts are `ok / warn / fail / missing` and are recomputed from cached
step outputs, so thresholds can be changed without recomputation. See `docs/AUDIT.md` for what changed
from v0.2, what was verified and what was not.

## Install

```bash
pip install -e .[mace,mp,generate,test]      # mace-torch, mp-api, pyxtal, pytest
export MP_API_KEY=...                         # optional: without it, competing phases come from Materials Project's public OPTIMADE endpoint
export MACE_MODEL_PATH=/path/to/model.model   # optional; default "medium-mpa-0" (mace_mp name)
```

## Use

**From other software - one call** (details and guarantees in `docs/INTEGRATION.md`):

```python
from heatup import screen, ScreenOptions

r = screen("work/BaTiO3/P4mm", stage="pre_md",             # "pre_md": relax + elastic + 0 K hull (cheap)
           options=ScreenOptions(operating_T=600, mobile_species=[], thresholds={"hull_fail_eV": 0.08}))
r.verdict      # "accept" | "reject" | "inconclusive"
r.reasons, r.e_hull_eV, r.gates                              # why, hull energy (eV/atom), per-gate status
r = screen("work/BaTiO3/P4mm", stage="post_md", options=...) # all four gates incl. MD and the T-dependent hull
```

**Interactive / notebooks:**

```python
from heatup import cfg, run_pipeline, screen_many, summary_rows

cfg.calc.model_overrides = {"BaTiO3": "BTO_MACE.model"}     # per-material fine-tuned model
cfg.hull.operating_T = 600
cfg.gates.mobile_species = []                               # ["Li"] for a superionic conductor

cfg.gates.enabled = ["mechanical", "vibrational", "thermodynamic"]     # gates are independent: pick any subset
cfg.phonon.fc_order = 3                                    # optional: third-order constants (pip install phono3py) -> kappa(T), linewidths
cfg.run.force = ["md"]                                      # recompute these steps (or "all"); [] = use the cache

report = run_pipeline("database/BaTiO3/P4mm", md_temperatures=[600])   # one phase, the enabled gates
print(report["overall"], report["flags"])                              # + stability/report_post_md.{json,png}

rows = screen_many(["input/candidates/X/a", "input/candidates/X/b"], out_dir="screening")   # many targets
```

`heatup.report.print_layout(root)` prints this tree with file sizes (the notebooks do it after every stage).

Sizing options (`supercell`, `min_length_A`, `max_atoms` of `phonon` / `fc3` / `md`) default to `None` = as needed: an explicit `supercell` wins, otherwise the smallest cell with perpendicular widths >= `min_length_A` (built-in default when `None`), and no atom limit unless you set one.

Directory layout (`<root>/<material>/<label>/`): `POSCAR` -> `relaxation/` `elastic/` `phonons/` `md/<T>K/`
`stability/` (`report_<stage>.json`, `result_<stage>.json`). Every step directory holds a `manifest.json`.
Trees: `database_root` (your targets, read/write), `candidates_root` (your input structures, **read-only**),
`competing_root` (everything HeatUp fetches, generates or mirrors as competing phases, with their results).

Each expensive step runs in a child process (`python -m heatup._worker <step> <phase_dir>`), which returns
all GPU memory to the OS and receives the live config as one JSON env var (`HEATUP_CONFIG`). Only
documented CUDA runtime failures are retried on CPU; real errors are reported once.

Generate and screen new compositions:

```python
from heatup.workflow import generate_and_screen
rows = generate_and_screen({"Ba": 1, "Ti": 1, "O": 3}, n=50, method="pyxtal", out_dir="screening")
# method="matgen" -> MatterGen CLI (cfg.generation.matgen_*), or register_generator("mine", fn)
```

## Free energy from one MD run (`H-TS`)

`G = <H> - T S`: the enthalpy is *measured* in the NPT `md` run (the same run as diffusion and VDOS), the entropy comes from its
velocity spectrum. No 0 K phonons, so imaginary harmonic branches are no obstacle. It replaces `"anharmonic"` / `"VDOS"`, which put
the MD phonons into the harmonic free energy and counted the anharmonic shift twice (Allen, PRB 92, 064106 (2015)); the old names now
mean `"H-TS"`.

```python
cfg.terms.vibrational = "H-TS"
```

The entropy of hopping ions is not in their phonons: G comes out too low. `heatup.analyze.hts.unreliable` detects it (a species
diffuses or has spectral weight near zero; the structure transformed; G(T) violates Gibbs-Helmholtz when there are several MD
temperatures) and the hull is then reported as *not decisive* (`warn`), never as stable or unstable.

**Fast-ion conductors: one colder run makes H-TS usable.** H is right even where ions hop; only S is not. With a second MD run at a
temperature where nothing hops, G is taken there and carried up with the measured H(T) (Gibbs-Helmholtz). For ions in a periodic
potential, where the exact answer is known, the error at 800 K falls from -243 / -147 / -45 meV per ion (barriers 0.10 / 0.15 / 0.25 eV)
to +2.8 / +1.9 / -2.5 with a run every 100 K. The estimated error (integration, plus the anchor's own error times T / T_anchor) is
reported; above `gates.hts_anchor_eV` the hull stays not decisive. Use `TI` where that is not enough, or where every species diffuses.

## Validation against measured free energies (`04_validation.ipynb`)

`G(T) - H(298 K)` of `H-TS` and `TI` for MgO (NIST-JANAF), HfO2 (heat capacity and entropy; monoclinic -> tetragonal transition) and Cu.
Two errors are kept apart: H-TS minus TI is the error of the *method*, TI minus experiment that of the *potential*. Results go to
`database_validation/`. Data, structures and figures: `heatup/validation.py`.

Both methods are corrected to leading order for the size of the MD cell (`terms.md_dof`): the 3 missing centre-of-mass modes and the
3 kT per cell held by the fluctuating cell, together a few meV/atom for 100 atoms above 1000 K.

## The hull in stages (`0K` -> `H-TS` -> `TI`)

```python
from heatup import screen_cascade, assess_cascade

rows = screen_cascade(["candidates/X/a", "candidates/X/b"], operating_T=600, out_dir="screening")    # computes level by level
rows[0]["verdict"], rows[0]["decided_by"], rows[0]["reason"]         # accept | reject | inconclusive
assess_cascade("database/X/a", levels=["H-TS"])                      # one level alone, from what is on disk
```

| level | per phase | rejects above (`cfg.cascade`) |
|---|---|---|
| `0K` | relaxation | `reject_0K_eV` = 100 meV/atom |
| `H-TS` | one MD run | `reject_hts_eV` = 50 meV/atom, only if the model is valid for the phase |
| `TI` | MD ladder + anchor | `gates.hull_fail_eV`; accepts below `gates.hull_ok_eV` |

Only the last level accepts. Phases where H-TS is not valid go on to TI; what cannot be computed is `inconclusive`, never rejected.
Competitors beyond `competitor_window_eV` of the 0 K hull get no MD. Elements without a usable finite-temperature free energy (O2, S,
I2: molten or gaseous) enter with their 0 K enthalpy, and a target that decomposes into one is `inconclusive`. The limits are
not calibrated yet. Code: `heatup/analyze/hts.py`, `heatup/cascade.py`.

Cost of a hull, without changing its answer: `plan.prune_irrelevant` (with `plan.prune_window_eV`) skips the competitors that cannot take
part in the decomposition of the target even if their free energy fell by the whole window; `ScreenOptions.competitor_md_temperatures`
leaves out the anchor temperature for them; `run.in_process = ["relax"]` loads the potential once for hundreds of small relaxations;
`md.dtype = "float32"` runs MACE MD several times faster (energies keep `calc.dtype`).

## Free energy by thermodynamic integration (`TI`, `TI_quantum`)

Exact classical G(T) of the potential, no phonon picture (imaginary harmonic branches, strong anharmonicity and mobile
ions are fine). Two pieces, both automatic:

1. step `frenkel_ladd` (`ti/frenkel_ladd.json`): mean cell at T_ref from the finished run `md/<T_ref>K` (else a short NPT of its
   own); NVT -> mean positions and a harmonic reference; switch the potential into the reference and back (Langevin BAOAB) ->
   G(T_ref).
2. the NPT `md` runs (the same runs as diffusion and VDOS) give H(T); Gibbs-Helmholtz integration from T_ref gives G(T).

```python
from heatup.analyze.ti import ladder
cfg.terms.vibrational = "TI"                  # or "TI_quantum" (+ harmonic zero-point correction)
cfg.ti.T_ref = 300.0                          # highest anchor temperature; lowered by itself where atoms hop (ti.T_ref_lower)
cfg.plan.md_temperatures = ladder(T_max=1500, dT=100)     # targets AND competitors; must cover cfg.hull.temperatures
```

`ti.reference` is the harmonic reference, built from the anchor's own NVT run at no extra cost: `"phonons"` (default: force
constants fitted to the forces of the run, positive also where the 0 K phonons are imaginary; the run is sampled more often, and
made longer if needed, when the relaxed cell is large; it is never replaced by another reference in silence), `"einstein"` (one
spring per species) or `"auto"` (both are tried on frames they were not built from, and the closer one is used). The converged G is
the same; the closer reference needs shorter switching. The spreads of both are in `frenkel_ladd.json` under `reference`. Neither
works where atoms hop.

T_ref is found automatically: the highest of `ti.T_ref`, `ti.T_ref_lower` (200, 150, 100 K) and the colder MD runs at which no MD
run shows diffusion; if an atom still leaves its site during the anchor's NVT run, nothing is switched and the next lower one is
tried (`tried` in the json). Where ions move, the anchor starts from the crystal heated to where they move and cooled slowly
(`ti.anneal_steps`): relaxed with fixed symmetry, ions can sit on sites that are no minimum (Li6PSe5I: 38 meV/atom too high), and
settling looks like hopping at any temperature. A few atoms may still flip between neighbouring
positions: each can hide at most kT ln 2, and the anchor is accepted while their sum stays below `ti.max_hop_error_eV` (1 meV/atom).
A flag says how far the relaxed structure is above its minimum: its 0 K hull
distance is too high by that. Above T_ref ions may diffuse: their entropy is in H(T). The runs must then follow H(T) closely:
`heatup.analyze.ti.missing_temperatures` names the ones still needed (estimate above `ti.max_path_error_eV`), and the cascade and
`screen` run them by themselves. One limit: an anchor holds ONE arrangement of the ions. If a phase has many arrangements of the
same energy (partly occupied sites), their entropy never shows in H(T) and G comes out too high, by up to kT ln W.

The hull does not decide (`heatup.analyze.ti.unreliable`) when a run on the path melted, its framework transformed, or the runs are
too far apart. Reported as flags: symmetry of the averaged structure, forward/backward dissipation, steep H(T) (possible
first-order transition on the path). For a phase that cannot be anchored at low T (e.g. cubic HfO2), anchor a neighbouring phase and cross the
transition. Code: `heatup/compute/ti.py`, `heatup/analyze/ti.py`; settings `cfg.ti`.

## Modules

`config` `constants` `paths` `structure` `calculator` `manifest` `runtime` - infrastructure ·
`relax` `elastic` `phonons` `md` `md_analysis` `vdos` `vibthermo` - computations ·
`fc3` (anharmonic diagnostics) · `mechanical` `structural_transition` `vibrational` `thermodynamic` - gates ·
`free_energy` `phases` `generation` - thermodynamic inputs ·
`api` (stable entry point) `pipeline` `workflow` `plotting` - orchestration ·
`builders` `report` `validation` - notebook helpers.

## Tests

```bash
pytest                 # 42 fast unit/analytic tests
pytest -m slow         # 11 end-to-end runs with ASE's EMT potential (Cu/Ag/Au), ~4 min
HEATUP_BACKEND=emt jupyter nbconvert --execute notebooks/03_binary_validation.ipynb
```

Notebooks: `01_structure_and_md` (prepare), `02_stability_analysis` (gates + hull), `03_binary_validation`
(Ag-Au-Cu: miscible vs immiscible, elastic moduli vs experiment). Convention (enforced by a test): notebooks hold
configuration and *visible loops* over steps/gates only - no `def`/`class`/`lambda`. Structure builders live in
`heatup.builders`, tables and figures in `heatup.report`, reference data in `heatup.validation`.

## Status

Verified on the EMT toy potential only; the MACE/CHGNet/M3GNet, Materials Project and MatterGen paths
have not been run (see `docs/AUDIT.md`, section 0). Thresholds still need calibration on BaTiO3 and a
diffusive system.
