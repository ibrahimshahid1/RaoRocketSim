# Plan: move the runner's outputs behind the job service (RW-S01-02)

Approved by the owner on 2026-12-12 with the amendments below. It is based on a read-only analysis of origin/main `391385c`. Line numbers refer to `src/lrekit/application/runner.py` at that commit unless noted. **V** = verified by reading code or running a command. **I** = inferred.

Tracking (Linear):
- IBR-47: web-app planning.
- IBR-50: M0–M1.
- IBR-48: CAD defects.
- IBR-49: D-02 re-baseline.

This plan is also kept as a Linear document. The repo copy is the one code changes are checked against.

## Owner decisions and amendments (2026-12-12)

**Product.** The web app is the long-term interface to LREKit. It grows alongside the components rather than waiting for a finished CLI. The first and only user for now is the owner. Refactor plan §16 is amended to match (§11 conflict 2 is resolved).

**Hosting and compute.**
- The web host is **node01**. Development happens on the Mac.
- Compute is a selectable provider: local now, Slurm with node01 as head next, then cloud (GCP or similar) with instance choices.
- Jobs may be spread across as many nodes as wanted.
- **Shared storage: NFS exported from node01** (option B in §4).
- **Slurm accounting (slurmdbd) will be enabled** as part of M5. That changes node01, so it is scheduled with the owner, not done ad hoc.

**Scope.**
- No domain restriction. Requests are unrestricted; every result carries a supported/research applicability stamp (§11 conflict 1).
- The prototype must show existing `builds/` runs through the backfill (§6).
- The wizard is today's `guided.py` questions, plus output choices, plus a side-by-side comparison step.
- The viewer has per-component tabs and user-selected sub-assemblies (§5).
- "Tolerances" means machining tolerances on the engine assembly (later; fields reserved in §1.5).
- CFD becomes a `simulation` job type (M8).
- The experimental-feedback design follows the owner's 2026-11-03 component-data plan and the pintle-valve multi-fidelity study (§7).

**D-02 is re-baselined (IBR-49).** The SP-125 v2 chart domain (eps 5–50) is accepted, and the eps 4.524 argfiles move into it. After IBR-49 lands, D-02 no longer causes failure-parity cases in §3. `test_13kn_sealevel_regen_allstl` stays failure-parity only for the IBR-48 assembly-interference and regen-brep memory findings, until those land.

**Amendment A1: spec structure.** The principle in §2 stands: anything that changes a number or a geometry is in the spec and the digest. How it is laid out changes:
- The top-level `EngineJobSpec` stays at the wizard's level.
- The 261 additions go into per-component sections (`components.<name>`). Each section has behaviour-preserving defaults, is covered by the digest, is hidden by the wizard, and is reachable through "Advanced" and the JSON editor. They are not flattened into one dataclass.
- `components.injector.movable` (54 settings) is deferred until the movable pintle has CAD and an authoritative host handoff. Until then its flags stay runner-only, and a spec that names it is refused.

**Amendment A2: wizard schema quality.** Many job fields are `Any` today (e.g. thrust as the string `"13 kN"`). M2 adds field metadata to the job dataclasses so the exported JSON Schema carries type, physical dimension/unit, choices, bounds and help text. That metadata uses `dataclasses.field(metadata=...)` or `Annotated`, and validation behaviour does not change. M2 acceptance includes a schema export test asserting every wizard field has a dimension or an enum.

**Amendment A3: host.** Superseded by the owner's choice of node01 (above). The Mac remains the development machine, with LocalBackend.

## M0–M1 implementation record (2026-12-13, Linear IBR-50)

**Status:** M0 and M1 are implemented and their acceptance criteria are met. Nothing is committed yet. `runner.py` is byte-identical to 391385c. The only other existing module that changed is `job_cli.py`, which gains the `lrekit service backfill` verb (+20 lines).

What was verified:
- All 4 argfiles were submitted and match the goldens. The full engine (106 s, 55 artifacts) and rao-bvp succeed. The two ε 4.524 argfiles fail at `S05.contour`, matching their failure goldens.
- Cancel: a soft cancel ends 0.29 s after the stage boundary, a hard cancel in 0.12 s.
- Backfill of `13kn_sl_full`: 102 of 102 files classified, 101 with a component.
- Tests: `tests/service` has about 560 tests and all pass. 654 pass with the module-identity and job-CLI tests included.
- The lock agrees with `.venv-jax` on all 62 pins.

**Where the implementation departs from the text above.** The text above still describes the original intent; where they differ, this list wins.
1. **Environment lock.** The lock is `locks/lrekit-universal.txt`, produced by `uv pip compile --universal` with hashes, plus `locks/overrides.txt`. It replaces `uv.lock` because the repo is not a uv project.
2. **Worker processes.** The worker is two processes instead of `python -I`:
   - a stdlib-only **supervisor**, which owns the lifecycle and is the only manifest writer;
   - a **job host**, which runs `runner.main` in-process and writes `outcome.json`.

   Both start with `-s`, plus `-P` on Python ≥ 3.11 (`_proc.ISOLATION_FLAGS`), and an explicit `PYTHONPATH` to the caller's `src`. `-I` would drop `PYTHONPATH`, and `.venv-jax`'s editable install points at the main checkout. The job host is tied to the supervisor so it dies with it.
3. **Events.** There is an 11th event type, `run_finished`. Artifact events are emitted once, at finalisation (classification after the run), not when each file is produced. The banner bridge's stage events are marked `provisional`. The supervisor emits corrective `stage_finished` events once the summary is split. Gate and warning events are deferred to M4.
4. **Cancel.** The runner is not edited, so cancel is checked at banner boundaries. A watcher thread polls `CANCEL` every 0.25 s and interrupts the main thread with SIGUSR1. The first SIGTERM raises `CancelledError`; a second one kills.
   - A soft cancel escalates to hard after 30 s (`worker.SOFT_CANCEL_ESCALATE_S`).
   - On a memory-limit breach the job host gets SIGTERM, then SIGKILL after 2 s, or at once at 1.1× the limit.
   - Process identity uses start-time tokens, so a reused pid is never signalled.
5. **`validate()`** does not parse argv with argparse. That arrives with the M2 spec compiler.
6. **Run status and exit code.** `run_status` uses the vocabulary in `record.py`. `exit_code` is null when an exception escaped in-process; the legacy CLI reports exit 1 for the same failure.
7. **Identity.**
   - `software_id` leaves out `lrekit_path`, so the same commit gets the same id in every checkout.
   - `numerics_env` (`JAX_*`/`XLA_*`) is also excluded. It is recorded in `provenance.json` and reported as a non-fatal difference.
   - The JAX compile cache is keyed per `environment_id`.

**Deferred or open (carried into M2/M3):**
- **`configuration_id`** is null everywhere because `identity.py` (RW-S14-01) does not exist yet. It is M2 work, together with the spec compiler, spec 1.2.0 and digest_version 2.
- **`LREKIT_REPO_ROOT`** is set by the worker but read nowhere. Either add a `paths.py` hook or drop it.
- **Unfilled `ArtifactRecord` fields:** `validity`, `frame` and `dimension_basis`. `validity` can be filled from the `.cad.json` `round_trip_inspection` data now; `dimension_basis` waits on the IBR-48 DimRecords.
- **Goldens** live only in the IBR-50 worktree (`builds/_goldens/391385c`) and carry no `provenance.service`. Regenerate them with `tests/service/parity/make_goldens.py`, and again under the new SHA once IBR-49 (D-02) lands.
- **Pump sub-assemblies** are empty in fresh fast-prism runs, because those pump files classify as mesh.
- **Untested:**
  - the Linux paths (`/proc`, `boot_id`, `PR_SET_PDEATHSIG`), which first run in CI ubuntu or at M5;
  - real out-of-memory enforcement on a large job;
  - the mid-stage cancels after the final fix.
- **Owner decisions:**
  - stale-generation sub-assembly membership in backfill;
  - S11/S14 stages marked `blocked` when `summary.json` exists;
  - the `chamber` vs `regen` component for wall and jacket;
  - the 600 s stale threshold;
  - the 30 s soft-to-hard escalation;
  - a start token for the submitter tie.

## 0. Starting point

- **Flag runner.** `runner.main()` is 7,006 lines with 330 `add_argument` calls (parser 2838–3797, pipeline 4058–6985). Its output is an untyped `summary.json` plus loose files in a cwd-relative `--out` (default `builds/nozzle_run`, `mkdir(exist_ok=True)` at 4361) (V).
- **Job path.** `EngineJobSpec` 1.1.0 (frozen dataclasses) → `resolve_engine_job` → `execute_engine_job` → `RunRecord` (uuid dir, atomic JSON, manifest-first, per-report sha256, `run_status` kept separate from `package_status`). It covers analyze/optimize at one point. `parts: reference_cad` is partial, and `_PART_ARTIFACT_KEYS = {}` (`execute.py:398`), so no part earns fidelity (RW-S11-02) (V).
- **Third pipeline.** `design_nozzle_v2(DesignInput)` in `application/design.py` is a third partial pipeline that the runner borrows from. The stage units below absorb it; do not add a fourth path.
- **Global state** (forces one process per job) (V):
  - the propellant registry `_REGISTERED`, mutated by resolution (`job.py:900-907`)
  - the matplotlib `plt` global (`_ensure_pyplot`, line 324)
  - process-wide JAX x64
  - cwd-relative `--out` and `repository_root()`
  - no `logging` (about 290 prints), no cancellation, no JAX compile cache
- **Concurrent edits.**
  - IBR-48 is changing `geometry/export.py` now. Next it touches `injector/coaxial.py`, `pump/{design,brep}.py`, `assembly/{interfaces,cad}.py`, `cooling/cad.py`, and the runner's pump `brep_diagnostics` block (about 6300).
  - The owner has uncommitted runner edits on the XPS near local line 6304, also in the pump region.
- **Costs** (V/I):
  - nozzle-only 24 s
  - rao-bvp flowfield 40 s / 1 GB
  - full-engine fast seed about 4 min
  - analyze job 17 s / 1.1 GB
  - MDO up to about 15 min
  - `--regen-brep` OOMs above 7 GB
  - CFD L3 wedge 35 h on 3 nodes

## 1. Target job service

### 1.1 Layout (new modules; the runner gets only call sites)

```
src/lrekit/service/
  api.py           validate / submit / status / cancel / events / artifacts (no web deps)
  spec_compile.py  argparse Namespace <-> EngineJobSpec compiler (+ decompile)
  record.py        RunRecordV2 (extends optimization/run_record.py, same atomic writer)
  manifest.py      ArtifactRecord, SubassemblyDef, file classifier (shared with backfill)
  events.py        EventSink (events.jsonl) + stdout banner bridge
  cancel.py        CancelToken          provenance.py  git/deps/platform
  identity.py      configuration_id (RW-S14-01)
  worker.py        `python -m lrekit.service.worker <run_dir>`: the only thing a backend launches
  stages/          s02_resolve s03_thermo s04_perf s05_contour s07_* s08_injector s09_pump s10_interface s11_* s12_figures s14_summary
  backends/        base local slurm (cloud later)
  backfill.py
apps/api/          FastAPI; Pydantic only here, via pydantic.TypeAdapter over the core dataclasses -> JSON Schema
apps/web/          React client
```

The core contracts stay dataclasses with `__post_init__` validation, as `job.py` does today. The wizard's JSON Schema is derived from those same dataclasses, so there is one contract, as refactor plan §3.3 requires.

### 1.2 Entry points

```python
validate(doc) -> ValidationReport        # resolve + capability checks + resource estimate, no side effects
submit(spec, *, backend="local", resources=None) -> RunHandle
status(run_id) -> RunStatus              # run_status, per-stage status, verdict, package_status, backend state, last seq
cancel(run_id, *, hard=False) -> None
events(run_id, since_seq=0) -> Iterator[Event]
artifacts(run_id, *, role=None, component=None, subassembly=None) -> list[ArtifactRecord]
```

The `job_kind` field selects the pipeline:
- `engine`, with workflow `analyze`, `optimize`, or `design_package` (new: the runner's pipeline, a fixed design point plus requested deliverables)
- `comparison`
- later, `simulation`, `fit` and `evidence_import` (§7)

### 1.3 Stage units

```python
class Stage(Protocol[InT, OutT]):
    id: ClassVar[str]; requires: ClassVar[tuple[str, ...]]
    def run(self, ctx: StageContext, inp: InT) -> StageResult[OutT]: ...

@dataclass
class StageContext:       # nothing global reaches a stage
    run: RunRecordV2; events: EventSink; cancel: CancelToken; workdir: Path
    artifacts: ArtifactWriter; figures: FigureFactory   # Agg Figure objects, never pyplot
    resolved: ResolvedDesignPoint

@dataclass
class StageResult(Generic[OutT]):
    status: Literal["succeeded", "failed", "blocked", "skipped"]
    output: OutT | None; gates: list[GateResult]; warnings: list[str]
    artifacts: list[ArtifactRecord]; summary_fragment: dict   # legacy summary.json keys it owns
```

A failed stage records its failure and the run continues to the summary assembler. That fixes "STEP failure exits without summary.json" (RW-S11-04) and the IBR-21 assembly abort.

| Stage id | Runner lines | Output | Legacy summary keys |
|---|---|---|---|
| S02.resolve | 4058–4133, 4363–4439 | materials, wall material, BuildPlan | run_defaults, material |
| S03.thermo | 4134–4362 | thermochemistry, F→Rt→ṁ | gamma, Rt |
| S04.performance | 4440–4460, 5093–5108 | perf, separation | performance, Cf, thrust_closure |
| S05/S06.contour | 4461–5092 | Contour + reliability/topology | backend, contour_method, epsilon, length_pct, theta_N/E_deg, contour_reliability, gate_2e3, throat_geometry, chamber, exit_radius |
| S12.contour_figures | 5109–5200 | MOC diagrams, flowfield, animations | (artifacts) |
| S07.wall_sizing / cooling / structural | 5201–5431 / 5432–5585 / 5586–5642 | RegenWallProfile, cooling, SP-125 screen | wall_sizing, wall_profile, cooling, structural |
| S08.injector | 5643–6232 | fixed or Son movable pintle, spray coupling | injector, spray_cstar_coupling |
| S09.pump / throttle_map | 6233–6458 / 6459–6536 | pump, drive, throttle table | electric_pump, pump_package |
| S11.injector_package + S12.injector_figures | 6537–6597 | pintle STEP set, figures | (injector cad) |
| S10.interface | 6598–6681 | bolted interface, mass ledger | (interface) |
| S11.wall_cad / regen_cad / assembly | 6682–6904 / 6905–6930 / 6931–6981 | solids, assembly, interference audit | (cad) |
| S11.viewer (new) | — | GLB/VTKJS derivatives | — |
| S14.summary / release / panel | 4923 (dict born), 6982, 6985 | summary.json, release readiness, panel | configuration_id, hardware_qualified, physical_release_readiness, model_registry_audit, model_provenance, flow_model_gates, reliability |

`summary` is created at 4923 and mutated by every later block. In the new design each stage returns its fragment, and `S14.summary` merges the fragments in legacy order. Parity is checked on that merged result.

### 1.4 RunRecordV2

`manifest.json` moves to schema 2.0.0. The v1 keys keep their meaning, and the new keys are:
- `job_kind`, `digest_version`, `configuration_id`
- `run_status`: queued, running, succeeded, failed, cancelled, blocked
- `verdict`: MET, CANDIDATE_VIOLATES, INDETERMINATE, SOLVER_FAILED, or null
- `stages[]`: id, status, timestamps, gates, warnings, error
- `artifacts[]`, `subassemblies[]`, `models_used[]` (§7)
- `provenance`, `backend` (name, native id, nodes, resources), and `events: "events.jsonl"`

A run directory is immutable once the run ends. Postgres indexes run directories and can be rebuilt from them.

### 1.5 Artifact record

```json
{ "artifact_id": "sha256:…", "path": "cad/pump/fuel/impeller.step", "bytes": 6912334,
  "role": "cad.part|cad.assembly|mesh|figure|animation|table|report|field|log",
  "component": "pump.fuel", "part_key": "fuel_impeller", "subassemblies": ["fuel_pump", "full_engine"],
  "format": "step", "units": {"length": "mm"},
  "frame": {"name": "engine", "transform": [16 floats], "placement_basis": "placeholder|interface_derived"},
  "fidelity": {"achieved": "L2", "supported_max": "L2", "basis": "producer_validated|path_only|backfilled"},
  "dimension_basis": {"sidecar": "impeller.cad.json",
     "counts": {"SOLVED": 14, "RULE": 6, "STANDARD": 2, "MFG": 3, "HEURISTIC": 4, "PLACEHOLDER": 1},
     "load_bearing_blockers": ["volute_center_radius"]},
  "validity": {"valid_solid": true, "watertight": true, "volume_m3": 2.1e-5},
  "stage": "S11.pump_cad", "configuration_id": "cfg:…",
  "derivatives": [{"kind": "glb", "path": "viewer/fuel_impeller.glb", "sha256": "…", "linear_tol": 0.1, "angular_tol": 0.1}],
  "tolerances": null, "tolerance_scheme": null, "status": "complete|partial|failed" }
```

- `dimension_basis` uses the 2026-11-11/13 `DimClass` set. No part is promoted to L4 while a load-bearing record is HEURISTIC or PLACEHOLDER.
- `tolerances` and `tolerance_scheme` are reserved nulls for RW-S11-07. They will be keyed by `(part_key, DimRecord.key)`, so sidecar keys must stay stable.
- The `ArtifactWriter` makes exporters return records rather than paths. That is the producer-validated handoff RW-S11-02 asks for, and it fills `_PART_ARTIFACT_KEYS`.

### 1.6 Events, cancellation, identity, provenance, isolation

**Events.** The worker appends one JSON line per event to `events.jsonl` and flushes each line. Each line carries `{run_id, seq, ts, type, stage, payload}`, where `type` is one of: stage_started, stage_finished, gate (name, value, limit, passed), warning, artifact, log, heartbeat (every 10 s), cancel_requested, cancelled, failed.
- Before extraction, a banner bridge redirects stdout to `log.txt`, maps the runner's stage banners to `stage_started`, and wraps every other line as a `log` event. No print needs editing.
- The API tails events and pushes them to the browser over SSE.

**Cancellation.** `CancelToken.check()` raises if `<run_dir>/CANCEL` exists or SIGTERM arrived.
- It is checked at stage boundaries and in host-side loops: channel-height steps, throttle points, MDO multistarts, per-part CAD, array members.
- It is never checked inside JAX-traced code.
- Hard cancel: SIGTERM to the process group, then SIGKILL (Slurm: `scancel`/KillWait).
- After a cancel, completed stage artifacts are kept and in-flight ones are marked `partial`.

**configuration_id (RW-S14-01).** `"cfg:" + sha256(strict canonical JSON)`, computed over:
- the resolved-inputs digest
- the contour digest
- the existing injector and pintle identities
- the `RegenWallProfile` digest
- the sorted `models_used` bundle ids

Software is deliberately excluded and gets its own `software_id`. Every artifact carries the id, and composing parts with mismatched ids is refused. The `--configuration-id` flag (about 4988) becomes `release.configuration_label`; if it does not match the computed id, release-evidence matching is refused. Today's `job_digest` uses `default=str`, which RW-S14-01 calls weaker, so the new digest must be strictly canonical.

**Provenance.** `provenance.json` holds:
- git sha, dirty flag, `diff_sha256`, branch
- Python, platform, arch
- `importlib.metadata` versions of jax, jaxlib, optimistix, equinox, numpy, scipy, matplotlib, CoolProp, rocketcea, cadquery, OCP, gmsh, trimesh
- `env_lock_sha256`

`software_id` is the hash of that document. The repo has no lockfile (V), so M0 adds a uv lock.

**Isolation.** One job is one `python -I -m lrekit.service.worker`.
- Use spawn, never fork after importing JAX.
- Set `MPLBACKEND=Agg`, `cwd=run_dir`, and an explicit `LREKIT_REPO_ROOT`.
- The worker registers propellants fresh, enables x64, and sets `jax_compilation_cache_dir` per `software_id` to recover compile time (I: confirm JAX 0.6.2 CPU support).
- The API process never imports JAX.

## 2. Flag → spec mapping

**Principle.** A flag that can change a number or a geometry must be in the spec, or the digest does not identify the result. Only presentation and terminal flags stay CLI-only.

Counts cover all 330 flags (V). The parity set is the 78 distinct flags in the 4 `examples/cli/*.args` files.

| Category (flags / parity) | A: existing field | B: add | C: output policy | D: CLI-only |
|---|---|---|---|---|
| requirements (11/0) | 7 `mission.*` | 3: isp_basis, throttle_range, reusable_cycles | | 1 `--requirements` |
| nozzle_operating_point (8/5) | 3: thrust, `variables.eps`, `models.contour_provider` | 5 `components.nozzle` | | |
| propellant_thermo_perf (17/4) | 5: propellant, oxidizer, fuel, Pc, OF | 12 `components.thermo` (mode, expansion, inlet states, η_c*, η_CF, Tc) | | |
| chamber_throat (11/6) | 0 | 11 `components.chamber` | | |
| solver_numerics (8/3) | 0 | 8 `models.contour_solver` (advanced) | | |
| release_evidence (3/0) | 0 | 3 `release.*` | | |
| regen_wall_thermal_structural (47/18) | 6: cooling arch, liner/closeout, channel w/h, t_wall | 41 `components.regen.*`, of which 3 gate flags → `policy.gates` | | |
| injector.fixed_pintle (18/8) | 5: injector arch, dp fractions, D_pintle | 12 `components.injector.pintle` (allow-infeasible → `policy.overrides`) | | 1 legacy `--injector-pressure-drop` |
| injector.spray_coupling (7/0) | 0 | 7 | | |
| injector.hardware_detail (46/0) | 0 | 46 `components.injector.hardware` | | |
| injector.movable_son (54/4) | 0 | 54 `components.injector.movable` (Cd-map hashes → `evidence_inputs` later) | | |
| feed_ledger (23/14) | 1 `architecture.feed` | 22 `components.feed` | | |
| electric_pump_drive (29/4) | 3: feed, N_rpm, burn_duration | 26 `components.electric`; throttle-map → operating_points (multipoint refused today, `job.py:739`) | | |
| cad_export (16/8) | 1 `cad_formats` | 6 regen-manifold/sleeve geometry | 9 per-component parts, assembly, regen_brep, sections | |
| ui_modes_output (10/4) | 1 `output_dir` | | 4 figures, complete_package preset | 5: `-i`, `--tags`, `--no-banner`, `--show`, `--list-materials` |
| mdo (22/0) | 14: workflow, objective, propellant, property table, OF mode, allow-incomplete, Pc bounds, pintle arch, film_frac, t_wall, ambient | 5 `models.optimizer` etc. | 1 mdo-export | 2: `--isp-sweep`, `--mdo-station-study` |
| **Total 330** | **46** | **261** | **14** | **9** |

- **Advanced tier.** Seven overrides go to `policy.overrides` and stamp the run as research tier: allow-chart-extrapolation, allow-throat-radius-extension, allow-unconverged, allow-infeasible-injector, allow-infeasible-pump, allow-open-pump-mesh, allow-incomplete-physics. The wizard hides those, `contour_solver` and `injector.movable` behind "Advanced".
- **Vocabulary.** The compiler translates the clashes RW-S01-02 names, such as `--feed-architecture pump_fed` → `feed: electric_pump`, and `--material` → liner/closeout.
- **Versioning.** Additive sections with behaviour-preserving defaults make this schema 1.2.0. Adding fields changes `asdict()`, which would silently change every `job_digest`. Introduce `digest_version: 2`, a canonical form that omits default-valued sections, and keep v1 digests verifiable.
- **Wizard.** It contains `guided.py`'s questions, plus `output_policy` choices, plus a "compare against…" step that creates a `comparison` job.

## 3. Migration sequence (strangler)

The runner goes behind the service first, and extraction comes after. With that order, the web app sees every runner output in M1 with zero runner edits.

**Step 1: legacy adapter.** A `design_package` job runs `runner.main(argv + ["--out", run_dir/"out"])` in the worker. `argv` comes from `decompile(spec)`, or passes through verbatim for `legacy_argv` jobs.
- The shared classifier (§6) turns `out/` into hashed `ArtifactRecord`s at production time.
- `summary.json` is split into `stages[]` by key ownership.
- The banner bridge supplies events, and cancel and provenance work from day one.
- If the runner dies before `summary.json`, the last banner reached is recorded as the failed stage.

**Step 2: flag compiler.** Test `parse(decompile(compile(parse(argv)))) == parse(argv)` on all 330 `dest`s. Run it for every parity argfile and for a generated corpus that toggles each flag. This proves the spec carries everything before any physics moves. `lrekit run job.yaml` (`workflow: design_package`) then works through the adapter.

**Step 3: extract stages.** Each extraction is one PR:
1. Add `stages/sNN_*.py` with typed I/O, turning the block's locals into explicit inputs.
2. Replace the runner block with `out = stage.run(ctx, inp); summary.update(out.summary_fragment)`.

Where others hold edits in a region, copy the block now and swap the call later.

| # | Stage | Reason | Concurrency |
|---|---|---|---|
| 1 | S14 summary assembler + S12 figures (FigureFactory replaces `plt`) | leaf, output-only, removes a global | clear |
| 2 | S02.resolve + S03.thermo | root dependency; isolates the propellant registry | clear |
| 3 | S04.performance + separation | small | clear |
| 4 | S05/S06.contour | biggest JAX block, consumed only via the contour dict | coordinate with IBR-42 (just changed `_solve`) |
| 5 | S07 sizing/cooling/structural | needs only contour + materials | clear |
| 6 | S08.injector (+ package, figures) | 590 lines; coaxial CAD is IBR-48 defect 1 | copy now, swap after IBR-48 |
| 7 | S09.pump + throttle map | XPS edits near local line 6304 + IBR-48 `brep_diagnostics` fix | after both land |
| 8 | S10.interface | IBR-48 defect 4 (`interfaces.py:479`) | after IBR-48 |
| 9 | S11 wall/regen/assembly + S11.viewer | IBR-48 defects 2–5, regen-brep OOM, interference gate | last |

**Step 4: thin runner.** `main` becomes parse → `compile` → `service.run_inline(spec)`, the same stage graph run in-process, and it keeps the printed results panel. The `_run_engine_mdo*` and `_run_requirements` paths dispatch to `workflow: analyze|optimize`.

**Parity suite.** It lives in `tests/service/parity/` under a `parity` marker. Run it on the Mac or XPS before each swap; it stays out of the 35-minute CI job.
- **Goldens.** Taken per baseline SHA (391385c, then the IBR-48 merge) by running the legacy runner. Store them outside git, in `builds/_goldens/<sha>/` or the object store.
- **Per stage:** check the `summary_fragment` keys and values. Strings and booleans must match exactly; numerics to rel 1e-9 (I: CPU JAX is deterministic for a fixed build). Any per-key loosening needs a recorded reason.
- **Artifact set:** the same `(role, component, part_key, format)` multiset.
  - STEP: compared by validity and volume (rel 1e-6), because files carry timestamps.
  - PNG: dimensions and non-blank.
  - CSV/JSON: exact.
- **Reference argfiles:**
  - `lox_rp1_13kn_copper_316l_full_engine.args` (52 flags, about 4 min) is the main gate.
  - `test_13kn_rao_bvp_flowfield.args` (20 flags, about 40 s) covers the contour stage.
  - `test_13kn_movable_pintle.args` and `test_13kn_sealevel_regen_allstl.args` are **failure-parity** cases. They fail today on D-02 (eps 4.524), RW-S11-03, regen-brep OOM, and the assembly interference gate. The test asserts the same failed stage and message until D-02 and IBR-48 resolve, then their goldens are regenerated.
  - The `examples/demo/*.args` files join once they are committed from the XPS.

## 4. Compute backends

```python
class ComputeBackend(Protocol):
    def capabilities(self) -> BackendCaps      # cpus, mem, gpu, arch set, arrays, mpi, walltime
    def submit(self, bundle: JobBundle, res: ResourceRequest) -> BackendHandle
    def submit_array(self, bundles: list[JobBundle], res, max_parallel: int) -> ArrayHandle
    def status(self, h) -> BackendStatus      # queued|running|succeeded|failed|cancelled|lost
    def cancel(self, h, hard=False) -> None
    def stream_events(self, h, since_seq: int) -> Iterator[Event]
    def fetch_artifacts(self, h, store: ObjectStore, include) -> FetchReport
```

A `JobBundle` is the run directory: `job.json`, `provenance.json`, and the env lock reference. `ResourceRequest` defaults come from `validate()`'s estimate (for example, full engine with regen-brep requests mem ≥ 12 GB).

**Local (now).**
- `Popen(worker, start_new_session=True)`
- a CPU/RAM admission semaphore
- status from the manifest plus pid liveness
- cancel by SIGTERM to the process group

**Slurm (next; node01 head).**
- **Submit over SSH first:** `sbatch --parsable`, `squeue`, `scancel`. Use a dedicated key restricted by a `command=` wrapper on node01, over LAN or Tailscale. slurmrestd needs JWT and slurmdbd; add it later only if a non-SSH client is needed.
- **Accounting gap.** The cluster-ops overview (11-25) lists slurmdbd as commented out, so `sacct` may lack finished jobs (I; re-check). Terminal state therefore comes from the worker-written manifest, and Slurm is consulted only for queued, running, or lost.
- **Arrays.** `sbatch --array=0-N%K` over `bundles.txt`, indexed by `$SLURM_ARRAY_TASK_ID`, then a dependent collect step (`--dependency=afterany:<array>`). `comparison` jobs (wizard side-by-side, baseline vs calibrated), sweeps, and the RANS sweep (§7) all use it.
- **Storage.** There is no shared FS today; cases are copied to each node's `/scratch/rrs`.
  - Option A: run roots on node01 at `/srv/lrekit/runs`, with rsync stage-in to `$SCRATCH` and stage-out on exit or SIGTERM. Events are delayed unless also shipped over ssh.
  - Option B (**chosen 2026-12-12**): NFS from node01. Shared storage is already an open cluster-ops item, and it makes events live.
  - Multi-node MPI CFD keeps per-node scratch either way (the mpirun + PRRTE pattern).
- **Code and env.** node01/02/04 are x86_64 (Ubuntu 26.04 and 22.04); node05 is arm64 under Lima, outside `mpi`.
  - Engine jobs: a uv venv per `env_lock_sha256` in `/scratch/rrs/envs/<hash>`, built once per node by a setup job. Code arrives as `git archive <sha>`, so it is clean by construction.
  - CFD: keep the Apptainer pattern already on node04 (`of13_resolute.sif`).
- **Cluster gotchas.** Slurm counts hyperthreads (`-c 2` per core); pmix cannot span nodes; the Mac must stay awake for node05.

**Cloud (later).** Either Slurm on GCP (Cluster Toolkit), which reuses this backend, or a Batch backend. `ResourceRequest` gains machine type and spot. `ObjectStore` goes filesystem → MinIO/S3 → GCS.

**Celery/Redis: recommend no Celery.**
- With Slurm as scheduler and subprocesses locally, Celery would be a second scheduler fighting for the same cores.
- Its ack and visibility model fits multi-hour jobs poorly.
- One owner gives no throughput case.
- Instead: a Postgres `jobs` table as the state machine, plus one asyncio dispatcher that submits, polls (squeue every 15 s), tails events, and notifies SSE through LISTEN/NOTIFY.
- Add Redis only if several API replicas ever need pub/sub.

## 5. Viewer support

- **Per-part GLB.** For each `cad.part`, `S11.viewer` wraps the solid in a one-part `cq.Assembly` with color and exports GLB. CadQuery 2.7.0 `Assembly.export` supports GLTF/GLB and VTKJS with `tolerance`/`angularTolerance` (default 0.1) (V).
  - glTF is defined in metres, so apply mm→m and the engine-frame transform explicitly (I: check CadQuery's unit handling).
  - STL-only parts (`regen.stl` 45 MB, `wall.stl`, `jacket.stl`) go through `trimesh` STL→GLB with optional decimation. This is a new dependency in the service env.
- **Sub-assemblies.** A registry `service/subassemblies.py` keyed on the 27 `PartSpec` keys (`optimization/build.py`):
  - `injector_assembly`: the coaxial 5-part set plus manifolds
  - `thrust_chamber`: wall, jacket, regen body, flange
  - `fuel_pump` and `ox_pump`: impeller, volute, diffuser, casing, shaft
  - `electric_drive` and `full_engine`

  Each run's manifest stores the resolved membership: `{key, label, members[], placement_basis, interference: {checked, max_overlap_mm3}}`. User-defined sub-assemblies are named member lists in Postgres. The client composes member GLBs from the per-artifact transforms, so a new sub-assembly costs nothing at run time.
- **Component tabs.** Tabs group by `artifact.component`: nozzle, chamber, regen, injector, pump.fuel, pump.ox, electrical, assembly. Each tab shows CAD, figures, the summary fragment, gates, and dimension-basis counts, with HEURISTIC and PLACEHOLDER dimensions highlighted from the `.cad.json` sidecar.

## 6. Builds-browser bootstrap (backfill)

`lrekit service backfill <dir>...` writes `manifest.inferred.json` into app storage and never into `builds/`. It uses the same classifier as step 1:
- **CAD and tables** (filename → role/component, per `DATAFLOW.md` §7):
  - `contour.csv` → table
  - `wall`/`jacket`/`regen.stl` → regen parts
  - `pintle/*.step` → injector parts
  - `pump/pump_parts/*` and `pump/pump_brep/*` → pump parts
  - `pump_bom.json` → report
- **Figures:** `*.png` → figures by name prefix.
- **Sidecars:** `*.cad.json` → dimension basis.
- **Summary:** `summary.json` → key ownership as in §1.3.
- **Legacy runs:** `vNNN/` (`metadata.txt`, `cli_*.csv`) → `legacy_csv`.
- **CFD folders:** `builds/results/*` (`sims/key_fields/*/{U,p,T,rho,Ma,C}.gz`, figures, sbatch logs) → `cfd_result`, figures only until mesh plus field pairs exist.

Seed it from `builds/_archive_2026-11-05/catalog.json`. Test it on `tests/13kn_sl_full`: 102 files, 34 summary keys, regen.stl, pump STEP, `pintle/`, `pump/`.

**Limits:**
1. **No argv** ("No build records its CLI command line"). There is no spec and no re-run, and comparison works only on summary fields.
2. **Hashes are taken at backfill time,** so the browser can claim nothing. It marks `basis: backfilled` and `achieved: null`.
3. **No placement** for loose parts; they are shown individually.
4. **Schema drift** across raosim → lrekit: unknown keys stay raw, and units are assumed SI.
5. **Silent failures:** a directory without `summary.json` gets `status: unknown`.
6. **Software unknown,** unless `model_provenance` says otherwise.

GLB derivatives are generated lazily and cached by source sha256.

## 7. Experimental-feedback hooks (research plan 2026-11-03; pintle test plan)

**Spec sections.** Reserve these in M2, typed but refused by `require_capability` while non-empty, so unsupported components stay explicitly unimplemented (plan §6):

```python
component_models: dict[QuantityKey, ComponentModelBinding]   # policy: baseline|prefer_supplied|require_evidence;
                                                             # artifact: ModelBundleRef(id, sha256); outside_domain: unavailable|baseline_fallback
evidence_inputs: dict[QuantityKey, list[DatasetRef]]
simulation_assessment: SimulationAssessmentSpec | None       # requirements ref, backend "openfoam_foundation_13"
```

Empty sections are omitted from `digest_version: 2`. Under `require_evidence`, a fallback leaves the requirement unmet and the verdict INDETERMINATE.

**Model identity in results (plan §5.1).** `manifest.models_used[]` = `{quantity, model_id, bundle_sha256, kind: analytic|fitted|fused, policy, fallback_reason, applicability}`. It covers every model, including today's analytic correlations from `model_provenance_dict`, and the bundle ids feed `configuration_id`. A baseline-vs-calibrated pair is a `comparison` whose members differ only in `component_models`. Its report diffs inputs, `models_used`, metrics, verdicts and artifacts. This is the wizard's side-by-side view and the plan's §8.4 exit evidence.

**Further job kinds:**
- **`evidence_import`.** Raw files are stored by sha256 and produce an immutable `Dataset`.
- **`fit`.** A `FitRequest` produces a frozen `ModelBundle` plus a pure evaluator, with a JAX port and an agreement check when gradients are needed.
  - It runs in a separate env outside JAX: Emukit AR1/NARGP, or the BoTorch/GPyTorch code in `aiaa_flow_linearity`, needs torch.
  - `assess` is a variant: leave-one-geometry-out; RMSE by stroke band, window-width error, 90% coverage.
- **`simulation`.** Its stages:
  1. plan: bind snapshot, geometry/domain hashes, operating point, BCs, mesh recipe, solver build
  2. case_gen
  3. execute
  4. extract (versioned; `p_rgh` → Pa; mass vs volumetric flux)
  5. collect (an immutable `SimulationRecord`; failed and unsupported states kept)

  The pintle RANS sweep (a few hundred geometries × strokes × Re, hours each) is `simulation plan` → N bundles → one array `%K` → dependent collect → optional `fit`. The GCI study is a sub-array over `mesh_level`. Cavitating points (σ) are flagged at extraction and excluded at fit time.

**Record locations.** Not designed in full here.

| Record | Lives in |
|---|---|
| RunRecord (any job kind) | run dir (immutable) → object store; Postgres index |
| Component identity: nominal `geometry_id`, as-built `article_id`/specimen + metrology | Postgres rows + metrology files in the object store |
| Dataset (`test_id`; raw sha256s, source kind with synthetic flagged, units and gauge/absolute reference, instruments, uncertainty) | immutable JSON in the object store + Postgres row |
| Measurement definition / observation operator ℋ (b≈s·sin(θ/2), A≈πDb, σ definition) | versioned doc referenced by datasets and extractors |
| ModelBundle | object store (content-addressed) + Postgres row |
| Evidence requirement | spec-referenced doc (RW-S14-02 package) |
| SimulationRecord | object store + Postgres |

RunRecord references the other records by `(id, sha256)` and never embeds them. Postgres is an index and can be rebuilt. Together this is RW-S14-02's single validation package.

## 8. Milestones

| M | Content | Size | Acceptance |
|---|---|---|---|
| M0 | uv lockfile; goldens on 391385c (and on the IBR-48 merge); RunRecordV2/Artifact/Event/Subassembly schemas | S, 2–3 d | Goldens for all 4 argfiles, including failure goldens |
| M1 | `service` skeleton, LocalBackend, worker isolation, legacy adapter, banner bridge, cancel, provenance, classifier, backfill | M, 6–8 d | All 4 argfiles run via `submit`; cancel reaches `cancelled` in < 5 s at a boundary; `13kn_sl_full` backfilled with components; **zero runner edits** |
| M2 | Spec 1.2.0 sections, compiler, digest v2, reserved research sections, JSON Schema export | M, 5–7 d | Round-trip on all 330 dests; old digests verify |
| M3 | `apps/` prototype: builds browser, run detail (stages, events, gates), component tabs, GLB viewer, sub-assemblies, submit, wizard v1 | L, 8–12 d | Owner opens `13kn_sl_full` and a fresh run; sees nozzle/injector/pump tabs and "injector assembly"; watches a run progress (Playwright smoke) |
| M4 | Extract stages 1–5 | L, 10–15 d | Per-stage parity green |
| M5 | SlurmBackend (SSH), env per lock, staging or NFS, arrays, `comparison` | M, 6–8 d | 2-variant comparison as an array on node01/02/04; scancel works; diff report renders |
| M6 | Stages 6–9 after IBR-48 and XPS edits land | L | Parity green; failure goldens regenerated |
| M7 | Thin runner | S–M | `main()` < 300 lines; parity and CLI output unchanged |
| M8 | `simulation` kind wrapping `simulation/openfoam/{case,handoff}.py` and the `moc_ext_cfd*` writers; VTKJS fields | L | One CFD case submitted, run on Slurm, extracted, collected, viewable |
| M9 | `evidence_import`/`fit`/`assess` (research plan §8 stages 1–3) | L | Plan §8.8 completion criterion |

## 9. Risks

1. **Hidden coupling in `main()`.** `_apply_complete_package_defaults` mutates `args`, `summary` is shared, and locals are reused across stages. The round-trip test and explicit stage inputs catch these.
2. **Merge conflicts** with IBR-48 and the XPS edits. Mitigation: no runner edits before M4, copy-then-swap, and the ordering in §3.
3. **Parity noise** from STEP timestamps, matplotlib, and the JAX build. Pin goldens to `software_id`.
4. **OOM.** regen-brep needs over 7 GB. Admission control is required, and an OOM must surface as a failed stage, not a lost job.
5. **Exposure.** The repo is public and unlicensed, with 21 tracked PDFs. Serve the app only on Tailscale/LAN with one owner login, and never serve `propulsion_texts` or KG content.
6. **Cluster heterogeneity and missing accounting** (§4).
7. **Final-vision scope** stalling M1–M4. Keep the reserved fields inert until their milestones.

## 10. Open owner decisions

1. ~~Web host~~ **Decided 2026-12-12: node01.**
2. ~~Storage~~ **Decided 2026-12-12: NFS from node01.**
3. Node environment: uv venv per lock, or Apptainer.
4. ~~Enable slurmdbd~~ **Decided 2026-12-12: yes, enable it in M5. It changes node01, so it is scheduled with the owner.**
5. Spec: 1.2.0 + `digest_version` (recommended), or 2.0.0.
6. Allow dirty-tree cluster runs.
7. GLB tolerance and `regen.stl` decimation target.
8. Thin runner (M7), or a frozen legacy runner.
9. `--configuration-id` becomes a checked label.
10. ~~Who resolves D-02~~ **Decided 2026-12-12: re-baseline into the SP-125 v2 domain (IBR-49).**
11. Object store (filesystem, MinIO, or S3).

## 11. Conflicts with the owner's documents

1. **"No domain restriction"** vs D-01/RW-PRG-05 (V1 domain), RW-S14-04 (out-of-domain refusals), and research plan §5.2 ("supported design runs remain within an assessed domain"). Proposal: requests are unrestricted, every result carries a supported/research applicability stamp, and refusals remain where a model has no answer.
2. **"Final vision; the web grows alongside"** vs refactor plan §16 (no GUI before the contract is stable) and the hardware program ("UI last by design"). Building only on `service.api` is consistent with §3.3. **Resolved 2026-12-12: refactor plan §16 amended by owner decision.**
3. **Tolerances in the manifest** vs RW-PRG-06. Tolerances, process routes and inspection plans need an export-control determination before leaving the owner. Keep them in owner-only storage, out of git and the public app.
4. **Public repo** vs `apps/` in the same repo. The app code becomes public while RW-PRG-02/03/04 (PDF purge, privatize, license) remain open.
5. **Order of work.** Research plan §8 orders pintle data → fit → engine comparison → CFD. The pintle test plan builds the RANS pipeline while the 8 baseline pintles are machined. Current CFD work is the nozzle (IBR-41) and no internal-hydraulics profile exists, so this plan keeps `simulation` generic and leaves the first profile to the owner.
6. **"Show existing builds/"** vs RW-S11-02. Backfilled artifacts are unverified and display without fidelity claims.
7. **Sub-assembly viewer** vs `export_engine_assembly`'s placeholder layout (z-shift at `assembly/cad.py:214`, 10 mm clearance). Placement is labelled interface-derived only where a producer supplies it (the coaxial injector does).
8. **Stale paths in research plan Appendix A.** It cites pre-rename paths (`raosim/mdo/job.py`, `raosim/openfoam/{case,handoff}.py`). The current paths are `lrekit/optimization/*` and `lrekit/simulation/openfoam/{case,handoff}.py` (V: both exist on origin/main).
