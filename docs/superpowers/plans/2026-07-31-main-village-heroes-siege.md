# Main Village Heroes and Siege Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deploy all detected Main Village heroes and the selected siege machine in built-in attacks.

**Architecture:** Correct the asset allowlists at the registry boundary, add one strict `DropSiegeAction` to the deployment schema, and teach the catalog/executor to use it through the existing validated point-action pipeline. Siege absence is optional only for `siege_name="all"`; named siege requests remain fail-closed.

**Tech Stack:** Python 3.12+, Pydantic 2, OpenCV, pytest, Ruff, mypy

## Global Constraints

- Reuse project-owned templates from `assets/templates`; accept no external paths.
- Keep the existing 1600x900 reference-coordinate validation and 0.85 icon threshold.
- Add no MuMu-specific fixed device coordinates.
- Preserve cancellation checkpoints and gem-exclusion validation.
- Implement production changes only after the corresponding regression test fails for the expected reason.

---

### Task 1: Correct hero and expose siege template allowlists

**Files:**
- Modify: `tests/main_village/test_assets.py`
- Modify: `src/autococ/main_village/assets.py`

**Interfaces:**
- Produces: `MainVillageAssetRegistry.deployment_hero_templates() -> dict[str, NDArray[np.uint8]]`
- Produces: `MainVillageAssetRegistry.deployment_siege_templates() -> dict[str, NDArray[np.uint8]]`

- [ ] **Step 1: Write failing registry tests**

Change the expected hero filenames to:

```python
{"q.png", "qg.png", "k.png", "r.png", "dragon_duke.png", "ht.png"}
```

Add a test that creates and decodes:

```python
{
    "wall_wrecker.png",
    "battle_bimp.png",
    "stone_slammer.png",
    "siege_barracks.png",
    "log_launcher.png",
    "flame_flinger.png",
    "battle_drill.png",
    "troop_launcher.png",
    "sky_wagon.png",
}
```

- [ ] **Step 2: Verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/main_village/test_assets.py -q
```

Expected: hero allowlist assertion fails and `deployment_siege_templates` is missing.

- [ ] **Step 3: Implement minimal registry changes**

Replace the glowing hero tuple with the ordinary hero filenames. Add `_SIEGE_TEMPLATE_FILENAMES` and a `deployment_siege_templates` method that calls the existing safe `deployment_template` loader.

- [ ] **Step 4: Verify GREEN**

Run the same pytest command and expect all `test_assets.py` tests to pass.

### Task 2: Add strict siege action and catalog generation

**Files:**
- Modify: `tests/deployment/test_models.py`
- Modify: `tests/deployment/test_catalog.py`
- Modify: `src/autococ/deployment/models.py`
- Modify: `src/autococ/deployment/catalog.py`
- Modify: `src/autococ/deployment/__init__.py`

**Interfaces:**
- Produces: `DropSiegeAction(type="drop_siege", siege_name: str, coords: CoordinateReference)`
- Updates: `DeploymentAction`
- Updates: `DeploymentCatalog.load_builtin`

- [ ] **Step 1: Write failing schema and catalog tests**

Add a model test that parses:

```python
{"type": "drop_siege", "siege_name": "all", "coords": "@heroes"}
```

and rejects a path-like siege filename. Add a catalog assertion that every built-in program with `@heroes` contains `drop_hero` immediately followed by `drop_siege`, with `siege_name == "all"` and `coords == "@heroes"`.

- [ ] **Step 2: Verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/deployment/test_models.py tests/deployment/test_catalog.py -q
```

Expected: Pydantic rejects the unknown `drop_siege` discriminator and the catalog lacks the action.

- [ ] **Step 3: Implement minimal schema/catalog changes**

Add:

```python
class DropSiegeAction(_PointAction):
    type: Literal["drop_siege"]
    siege_name: str
```

Validate `"all"` or a single PNG filename with `_validate_template_name`. Include it in `DeploymentAction`, public exports, point-action checks, and template-name ownership checks. When the catalog handles `heroes`, append both the all-heroes action and an all-siege action at `@heroes`.

- [ ] **Step 4: Verify GREEN**

Run the same focused pytest command and expect all selected tests to pass.

### Task 3: Execute detected siege safely

**Files:**
- Modify: `tests/deployment/test_executor.py`
- Modify: `src/autococ/deployment/executor.py`

**Interfaces:**
- Consumes: `DropSiegeAction`
- Consumes: `DeploymentAssets.deployment_siege_templates()`
- Produces: optional all-siege execution and fail-closed named siege execution

- [ ] **Step 1: Write failing executor tests**

Extend `FakeAssets` with `deployment_siege_templates`. Add tests proving:

1. A detected all-siege icon produces `select icon -> deploy point` taps.
2. No detected all-siege icon skips only the siege action and still deploys a later troop.
3. A named siege not present in `deployment_siege_templates` raises `DeploymentSafetyError` before any tap.

- [ ] **Step 2: Verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/deployment/test_executor.py -q
```

Expected: the schema/executor cannot prepare or execute the new siege action.

- [ ] **Step 3: Implement minimal executor support**

Add `deployment_siege_templates` to `DeploymentAssets`. Treat `DropSiegeAction` as a point action. For `siege_name="all"`, scan only the siege allowlist, deduplicate identical detected centers, return zero or one center, and raise `DeploymentSafetyError` if distinct siege slots are simultaneously detected. For a named siege, require the filename in the siege allowlist and resolve it through the existing bounded template-center finder.

- [ ] **Step 4: Verify GREEN**

Run the same focused executor tests and expect all to pass.

### Task 4: Full verification and review

**Files:**
- Verify all modified production and test files

**Interfaces:**
- Consumes the completed registry, schema, catalog, and executor changes.

- [ ] **Step 1: Run formatting and static checks**

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m mypy src
```

Expected: both commands exit 0.

- [ ] **Step 2: Run the complete test suite**

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Expected: zero failed tests.

- [ ] **Step 3: Verify against the captured MuMu frame offline**

Run OpenCV template matching over the supplied screenshot and confirm the ordinary hero templates and `stone_slammer.png` exceed 0.85 while the executor uses only project-owned allowlists.

- [ ] **Step 4: Request independent code review**

Provide the reviewer the base and head diffs plus these requirements: deploy available heroes, deploy selected siege, skip optional absence, reject unsafe named templates, and preserve existing safety checks. Address all critical and important findings before completion.
