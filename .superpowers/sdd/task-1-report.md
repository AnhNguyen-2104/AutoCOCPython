# Task 1 Report: Main Village Army Review Recognition

## Scope

Implemented `MainScene.ARMY_REVIEW`, project-owned Army Review templates, and fail-closed two-anchor recognition. No MuMu interaction or ADB input was performed.

## TDD Evidence

### RED

Before creating any fixture or template asset, ran:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village\test_assets.py tests\main_village\test_vision.py -q
```

Result: exit `1`; `6 failed, 20 passed in 7.60s`.

The failures demonstrated the absent Army Review roles, templates, approved fixture, and its scene behavior:

- `test_registry_requires_exact_project_owned_roles`
- `test_project_army_review_templates_are_decoded_and_immutable`
- `test_approved_fixture_hashes_are_explicit`
- `test_observes_current_my_army_review_fixture`
- two parameterizations of `test_my_army_review_requires_each_anchor`

### GREEN

After the minimal implementation, ran the same focused suite:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\main_village\test_assets.py tests\main_village\test_vision.py -q
```

Result: exit `0`; `26 passed in 8.59s`.

## Approved Assets

The fixture was copied byte-for-byte from the approved native capture. The templates were cropped without rescaling, recoloring, enhancement, or synthetic pixels.

| Asset | SHA-256 | Dimensions | Source crop |
| --- | --- | --- | --- |
| `tests/fixtures/main_village/army_review_1600x900.png` | `5d2728447cc75cef42fb6727d6fe1a3fe56200cd3b368ab623920613ac377856` | 1600x900 | complete approved capture |
| `assets/templates/main_army_title.png` | `42e2a8cd8d2166a4eb4882fadb1f6b5f7752ed8a7f2dbbb43a70a8238b3a5a53` | 160x47 | `(245, 68, 405, 115)` |
| `assets/templates/main_army_attack.png` | `bb77aedc19e1ce045319fcac0c27df5366e46bf578ce94924ee2ca64895659a7` | 311x72 | `(1258, 766, 1569, 838)` |

## Changed Files

- `src/autococ/main_village/models.py`
- `src/autococ/main_village/assets.py`
- `src/autococ/main_village/vision.py`
- `tests/main_village/test_assets.py`
- `tests/main_village/test_vision.py`
- `tests/fixtures/main_village/army_review_1600x900.png`
- `assets/templates/main_army_title.png`
- `assets/templates/main_army_attack.png`
- `docs/superpowers/plans/2026-07-28-main-village-army-confirm.md`

## Verification

```text
pytest tests/main_village/test_assets.py tests/main_village/test_vision.py -q: 26 passed
ruff check src tests: All checks passed!
mypy --strict src: Success: no issues found in 41 source files
git diff --check: exit 0
```

## Self-review

- Recognition runs after Result/Opponent/Battle checks and before Match Menu/Home checks.
- `army_title` is searched only in `frame[:round(height * 0.25), :round(width * 0.45)]`.
- `army_attack` is searched only in `frame[round(height * 0.65):, round(width * 0.60):]`.
- The scene is returned only when both anchors meet the existing threshold; blanking either exact anchor returns `UNKNOWN` with no action centers.
- Confidence is the lower of the two anchor scores, and only the Army Attack center is returned with its lower-right ROI offset restored.

## Commit

`f4de8ec` — `feat: recognize main village army review`

## Concerns

None for Task 1. Task 2 still owns confirmation tapping and engine branching.
