# HeatUp 0.5

Automatic, temperature-aware stability assessment of a crystal with a machine-learning potential
(MACE-MP by default), plus an optional generative front end for new candidate structures.

| gate | question | evidence |
|---|---|---|
| **1** mechanical | positive-definite stiffness matrix (Born-Huang)? | relaxed-ion elastic tensor (Voigt/Reuss/Hill moduli) |
| **0** structural transition | did the structure stay in its basin? | block-averaged positions, cell strain, symmetry breaking in the MD |
| **2** vibrational | soft modes? | MD VDOS (momenta VACF) and harmonic phonons |
| **3** thermodynamic | above the T-dependent convex hull? | G(T) = H0 + F_vib + F_el + F_mag + F_conf, the *same* method for every phase |

Compute order is cheapest-first (`relax -> elastic -> [1] -> phonons -> MD -> [0][2] -> hull -> [3]`);
a failed gate stops the funnel. Verdicts are `ok / warn / fail / missing` and are recomputed from cached
step outputs, so thresholds can be changed without recomputation. See `docs/AUDIT.md` for what changed
from v0.2, what was verified and what was not.

## Install

```bash
pip install -e .[mace,mp,generate,test]      # mace-torch, mp-api, pyxtal, pytest
export MP_API_KEY=...                         # only for Materials Project downloads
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

**Studying given materials - the notebooks** (`01_prepare` -> `02_compute` -> `03_analysis`, one folder tree):

```python
from heatup import cfg, prepare_project, run_plan, run_analysis, evaluate, evaluate_all, status

cfg.calc.model = "BTO_MACE.model"                           # the potential (file or mace_mp name); per material: cfg.calc.model_overrides
cfg.hull.operating_T = 600
cfg.analysis.mobile_species = []                            # ["Li"] for a superionic conductor
cfg.gates.enabled = ["mechanical", "vibrational", "thermodynamic"]     # gates are independent: pick any subset
cfg.terms.vibrational = "harmonic"                          # free-energy model of the hull: "harmonic", "H-TS", "TI", ...
cfg.run.force = ["md"]                                      # recompute these steps (or "all"); [] = use the cache

prepared = prepare_project(run_list)       # 01: structures + competing phases on disk, plan.json per phase (no calculator)
run_plan()                                 # 02: run what the plans ask for, cheapest first; resumable, each step in its own process
run_analysis(); reports = evaluate_all()   # 03: read the files and judge them (no calculator; DFT results in the same files work too)
status()                                   # what is done / pending / failed, per phase and step
```

**Many candidates:** `screen_many(targets, out_dir="screening")` (0 K pre-screen, then the enabled gates of the survivors) and
`screen_cascade(targets, operating_T=600)` (hull in stages, below).  `heatup.analyze.report.print_layout(root)` prints the tree.

Sizing options (`supercell`, `min_length_A` / `min_cell_A`, `max_atoms` of `harmonic` / `perturbative` / `md` / `ti`) default to
`None` = as needed: an explicit `supercell` wins, otherwise the smallest cell with perpendicular widths >= the minimum length
(built-in default when `None`), and no atom limit unless you set one.

Directory layout (`<root>/<material>/<label>/`, `heatup.core.layout`): `POSCAR` `plan.json` -> `relaxation/` `elastic/`
`phonons/<level>/` `md/<T>K/` `ti/` `stability/` (`report_<stage>.json`, `result_<stage>.json`).  Every step directory holds a
`step_<step>.json` (task, options fingerprint, input hashes, result).  Two trees: `candidates_root` holds structures (yours,
Materials Project downloads, generated ones); `database_root` holds everything computed - targets *and* competing phases.

Each expensive step runs in a child process (`python -m heatup.compute.runtime <step> <phase_dir>`), which returns all GPU
memory to the OS and receives the live config as one JSON env var (`HEATUP_CONFIG`). Only documented CUDA runtime failures
are retried on CPU; real errors are reported once.

Generate and screen new compositions:

```python
from heatup import generate_and_screen
rows = generate_and_screen({"Ba": 1, "Ti": 1, "O": 3}, n=50, method="pyxtal", out_dir="screening")
# method="matgen" -> MatterGen CLI (cfg.generation.matgen_*), or heatup.prepare.generation.register_generator("mine", fn)
```

**Used by:** [SSE-AL](https://github.com/CibranLopez/SSE-AL) (active learning of ionic conductors) calls `screen`, `run_step`,
`build_md_cell` and shares `cfg` and the folder layout; its `tests/test_heatup_contract.py` checks that contract with EMT.
Keep `docs/INTEGRATION.md` in step with any change to those names.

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
temperatures) and the hull is then reported as *not decisive* (`warn`), never as stable or unstable. Use `TI` for those phases.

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

## Free energy by thermodynamic integration (`TI`, `TI_quantum`)

Exact classical G(T) of the potential, no phonon picture (imaginary harmonic branches, strong anharmonicity and mobile
ions are fine). Two pieces, both automatic:

1. step `frenkel_ladd` (`ti/frenkel_ladd.json`): NPT at `ti.T_ref` -> mean cell; NVT -> mean positions and one spring per
   species; switch the potential into an Einstein crystal and back (Langevin BAOAB) -> G(T_ref).
2. the NPT `md` runs (the same runs as diffusion and VDOS) give H(T); Gibbs-Helmholtz integration from T_ref gives G(T).

```python
from heatup.analyze.ti import ladder
cfg.terms.vibrational = "TI"                  # or "TI_quantum" (+ harmonic zero-point correction)
cfg.ti.T_ref = 300.0                          # structure must hold, no hopping (checked; metastable is fine)
cfg.plan.md_temperatures = ladder(T_max=1500, dT=100)     # targets AND competitors; must cover cfg.hull.temperatures
```

Checks reported as flags: atoms leaving their sites at T_ref (anchor invalid -> the phase leaves the hull with the
reason), symmetry of the averaged structure, forward/backward dissipation, steep H(T) (possible first-order transition
on the path). For a phase that cannot be anchored at low T (e.g. cubic HfO2), anchor a neighbouring phase and cross the
transition. Code: `heatup/compute/ti.py`, `heatup/analyze/ti.py`; settings `cfg.ti`.

## Modules

`heatup.core` (`config` `layout` `ledger` `contributions` `provenance` `migrate`) - settings, folder layout, step records ·
`heatup.prepare` (`plan` `phases` `export` `generation`) - structures, competing phases, plans, inputs for other codes ·
`heatup.compute` (`runtime` `execute` `calculator` `static` `harmonic` `quasiharmonic` `perturbative` `md` `ti`) - the steps ·
`heatup.analyze` (`gates` `hull` `thermo` `terms` `vibrations` `trajectory` `hts` `ti` `evaluate` `report` ...) - reads files only ·
`heatup.screen` (the entry point for other software) · `heatup.cascade` (hull in stages) · `heatup.validation` (reference data).

## Tests

```bash
pytest                 # fast unit/analytic tests
pytest -m slow         # end-to-end runs with ASE's EMT potential (Cu/Ag/Au), a few minutes
```

Notebooks: `01_prepare`, `02_compute` (optional), `03_analysis`, `04_validation`.  Convention for these numbered notebooks (enforced by `tests/test_notebooks.py`; unnumbered ones such as `compare-Fv` are scratch):
notebooks hold configuration and *visible loops* only - no `def`/`class`/`lambda`; tables and figures live in `heatup.analyze.report`,
reference data in `heatup.validation`.

## Status

Verified on the EMT toy potential only; the MACE/CHGNet/M3GNet, Materials Project and MatterGen paths
have not been run (see `docs/AUDIT.md`, section 0). Thresholds still need calibration on BaTiO3 and a
diffusive system.
