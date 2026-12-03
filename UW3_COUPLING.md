# goSPL hosted by underworld3: fork patches

goSPL is driven step by step by `underworld3.coupling.surface.backends.gospl`
(an underworld3 tectonic model on the same `COMM_WORLD`). These patches make
that possible; each is backward compatible: a YAML run through
`Model.runProcesses` / the `gospl` command behaves exactly as before.

| # | File | Patch | Why |
|---|---|---|---|
| a | `gospl/model.py` | The body of the `runProcesses` loop moved, unchanged, to `Model._runStep()`. New `Model.advance(dt=None, output=False)`: one step from `tNow` (paleo update, outputs only if `output`, `_runStep`, `tNow += dt`); refuses to pass the YAML `time: end`. | The host owns the clock and calls one interval at a time. Named `advance` because `self.step` is already the output counter (`WriteMesh`). |
| a | `gospl/sed/hillslope.py` | `_hillDt`: the cached linear-hillslope operator `(I - Cd dt L)` is also rebuilt when `dt` changes. | `advance` may change `dt`; the cache assumed a constant one. The decision stays collective (`dt` is the same on every rank, and the existing `allreduce(LOR)` is kept). |
| b | `gospl/mesher/tectonics.py` | New `setTectonics(uplift=None, velocity=None)`: rates at the owned vertices (global Vec order), scattered to the ghosts; sets `tecHost`, after which `getTectonics` no longer reads the YAML events (it still advects with the imposed velocity each step). New `advect(dt=None)`: advects the surface fields now, over `dt`. The node/face velocity set-up of `getTectonics` moved to `_setNodeVelocity()` (shared); `_ownedToLocal()` uses the scratch `tmp1`/`tmpL` and zeroes them. | The host computes uplift and velocity from its own model every interval; it must not be overwritten by a YAML event, and advection is needed separately from the surface processes. |
| c | `gospl/model.py` | `Model(..., abort_on_error=True)`; False skips `_install_mpi_abort_excepthook`. | The hook calls `MPI.COMM_WORLD.Abort(1)` on any uncaught exception, which would kill a host that handles its own errors (and pytest). Default unchanged. |
| d | `gospl/mesher/tectonics.py`, `gospl/flow/gwplex.py`, `gospl/tools/addprocess.py` (+ AGENTS/design docs) | Option prefixes `advect_` -> `gospl_advect_`, `gw_` -> `gospl_gw_`, `gw_solute_` -> `gospl_gw_solute_`, `oro_` -> `gospl_oro_`. | Generic prefixes could pick up a host's options (or set defaults such as `advect_sub_pc_factor_shift_type` in the shared options database that a host solver reads). **User-visible:** an override `-advect_ksp_type ...` is now `-gospl_advect_ksp_type ...`. |
| f | `gospl/tools/inputparser.py`, `gospl/tools/constants.py`, `gospl/eroder/SPL.py`, `nlSPL.py`, `soilSPL.py` (+ AGENTS magic numbers) | New key `spl: limiter` (`self.splLimiter`, default `SPL_LIMITER_SCALE = 1.0e-2`, the old literal): the flat limiter `dh/(dh + limiter)` on the stream-power incision. | The 1 cm scale is in absolute elevation units: on a non-dimensional host model (relief ~0.1) it cut the incision ~3x (7.2e-4 vs 2.0e-3 for uwsp/fastscape per interval). The backend sets `1e-6` of the initial relief unless given (`spl_limiter=`). Default unchanged. |
| e | `gospl/__init__.py` | `-options_left 0` is set only when goSPL itself initialised PETSc (`petsc4py.PETSc` not yet imported). | It is an unprefixed global option: a host that imported PETSc first owns its unused-option report. `petsc4py.init(sys.argv)` is a no-op when PETSc is already initialised. |

The backend moves the topography with the coupler's semi-Lagrangian step by
default. goSPL's own advection (`setTectonics(velocity=...)` + `advect`) is
the backend's `native_advection=True`, sub-stepped to half the shortest edge
per step: it also carries `cumED`, soil and stratigraphy, but its
finite-volume schemes diffuse. A bump carried 2 cells per interval was off by
25 % of its amplitude, against 3 % for the semi-Lagrangian step.

Not patched, and why it is acceptable for a host:

* `COMM_WORLD` is hard-coded throughout: the host must run on the whole of `COMM_WORLD` (the backend checks that its communicator is identical or congruent to it).
* The Fortran module holds the mesh of the last `Model` built: one live model per process (the backend retires the previous surface).
* `Model.__init__` and `destroy` print a few lines on rank 0 even with `verbose=False`.
* Every rank reads the YAML and the mesh: the run directory must be on a shared filesystem. A rank that cannot read them fails alone inside `Model()` and, with `abort_on_error=False`, leaves the others waiting in a collective; the backend checks on every rank first and raises on all of them.
* `makedir: False` deletes an existing `output` in the run directory (`_createOutputDir`): the backend warns before, and by default runs in a new directory.
* Sentinels and limits are absolute elevations (`BOUNDARY_FLOW_SENTINEL = -1e6`, the `1e7` spill clamp of `pitfilling`, `1e8` in `functions.F90`), and the solvers' relative tolerances apply to the absolute elevation in the hillslope solve: the backend hands goSPL the elevation from a datum (the base level's mean), with the sea of a surface without one `1e5` below it. Held absolute, a box at 9e5 m eroded 1e-3 differently from the same box at 0 (hillslope solve), and one below -1e5 was all sea.
* `SPL._getEroDepRate` caps the deposition coefficient `G A / Q` at 0.99; at a headwater `Q = P A`, so the cap departs from Yuan et al.'s law once `G >= 0.99 P`: the backend refuses `G >= 0.99 min P`.
* `larea` sums the unsigned Voronoi partitions of the triangles: on a mesh with obtuse triangles the areas overlap (a jittered grid overcounts a box by 4 %). The backend gives goSPL a mesh with no obtuse triangle (the hex lattice of `box_triangulation`).
* The per-process volumes of a step are in `Eb` (the fluvial rate of the last step, deposition positive) and `cumED` (every process): the backend's budget reads them; `cumED - Eb dt` is the hillslope change.

Build into a scratch target (macOS needs the SDK for gfortran's link step):

```bash
export SDKROOT=$(xcrun --show-sdk-path)            # macOS only
python -m pip install --no-deps --target <dir> meson meson-python pyproject-metadata ninja \
    numpy-indexed ruamel.yaml pyshtools astropy pyerfa astropy-iers-data xarray boule
PATH=<dir>/bin:$PATH python -m pip install --no-deps --no-build-isolation --target <dir> <this fork>
```
