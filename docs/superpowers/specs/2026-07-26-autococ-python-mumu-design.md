# AutoCOC Python for MuMuPlayer — Design Specification

Date: 2026-07-26  
Status: Approved in conversation  
Target: Python 3.12 desktop application for Windows

## 1. Objective

Build a new Python automation engine for Clash of Clans on MuMuPlayer. The new application reuses approved image templates, ONNX models, coordinates, and JSON combo definitions from the existing `AutoCOCVN` distribution, but does not import or depend on its compiled `.pyd` modules, license system, anti-tampering code, updater, or executables.

Version 1 controls one running MuMuPlayer instance. The architecture keeps each emulator behind an independent `DeviceSession` and `BotWorker` so a later release can support 5–10 instances without rewriting the automation engine.

## 2. Scope

### 2.1 Included

- Windows desktop GUI in Vietnamese using CustomTkinter.
- Automatic MuMuPlayer/ADB discovery with manual `host:port` fallback.
- Main Village attack automation.
- Builder Base attack automation for both battle stages.
- Independent automatic wall-upgrade policy for Main Village and Builder Base.
- Clan Games automation based on the behavior and task taxonomy exposed by the reference tool.
- Built-in deployment combos and custom JSON combos.
- OpenCV template matching, OCR, and ONNX inference using approved reference assets.
- Safe pause, stop, reconnect, recovery, logging, and diagnostic screenshots.
- Persistent per-device configuration and statistics.

### 2.2 Excluded

- The removed “Smart” mode that automatically alternates villages while Main Village troops train.
- Clan Capital, donations, account switching, license activation, anti-tampering, and auto-update.
- Direct use, decompilation, or patching of the reference `.pyd` modules.
- Multiple simultaneous MuMuPlayer instances in version 1.
- Automatic gem spending under any circumstance.

## 3. User-Selected Modes

The operator explicitly selects one mode before starting:

1. `Làng chính`
2. `Làng đêm`
3. `Trò chơi Hội`

The engine does not silently change the selected top-level mode. Clan Games may navigate between villages only when required by the accepted Clan Games task.

## 4. Architecture

```text
CustomTkinter GUI
    |
BotController
    |
BotWorker (one worker in version 1)
    +-- MainVillageEngine
    +-- BuilderBaseEngine
    +-- ClanGamesEngine
    +-- WallUpgradeEngine
    |
DeviceSession
    |
MuMuAdapter --> ADB --> MuMuPlayer --> Clash of Clans

VisionEngine
    +-- SceneDetector
    +-- TemplateMatcher
    +-- ResourceOCR
    +-- TroopBarScanner
    +-- WallAnalyzer
    +-- ONNX models

ConfigStore
AssetRepository
EventLog
DiagnosticCapture
```

The GUI and feature engines never execute raw ADB commands. They depend on the `DeviceSession` interface, allowing MuMu-specific discovery and connection behavior to change independently.

## 5. Component Responsibilities

### 5.1 `MuMuAdapter`

- Discover devices reported by `adb devices`.
- Detect running MuMu processes and candidate local ADB ports.
- Accept a manually entered ADB endpoint as a fallback.
- Connect, disconnect, and verify device responsiveness.
- Query physical screen size and normalize coordinates.
- Capture screenshots and perform tap, swipe, key, and text actions.
- Launch or refocus `com.supercell.clashofclans`.

### 5.2 `DeviceSession`

Provides a stable interface for screenshot and input operations. It rate-limits commands, records latency, rejects actions after cancellation, and owns recovery of a single emulator connection.

### 5.3 `VisionEngine`

- Detect the current game scene before any action.
- Reuse copied templates from the approved reference asset set.
- Load `smart_farm.onnx`, `deploy_zone.onnx`, and `spell_target.onnx` where their observed behavior is needed.
- Read resources and counters through OCR/template-number recognition.
- Scan available troops, spells, heroes, and battle machines.
- Return detections with confidence scores and coordinates in normalized screen space.
- Never click directly.

### 5.4 `BotController` and `BotWorker`

- Own start, pause, resume, stop, and cancellation.
- Run one explicit top-level mode.
- Publish structured events to the GUI without updating widgets from the worker thread.
- Enforce state timeouts and bounded recovery attempts.
- Stop safely when confidence or connection quality is insufficient.

### 5.5 Feature Engines

- `MainVillageEngine`: army readiness, matchmaking, resource filtering, deployment, battle completion, and return-home flow.
- `BuilderBaseEngine`: first-stage deployment, battle-machine ability, second-stage transition, troop rescan, second-stage deployment, and result handling.
- `ClanGamesEngine`: task-panel detection, allowed-task selection, excluded-task filtering, village selection, army preparation, progress tracking, completion, and bounded task recovery.
- `WallUpgradeEngine`: a shared state machine with independent policies and counters for each village.
- `DeploymentEngine`: built-in combos and validated custom JSON action sequences.

## 6. Main Village Flow

1. Verify ADB, game package, and Home Village scene.
2. Read army readiness. In Main Village mode, wait and recheck while troops are training.
3. Open matchmaking and capture the opponent scene.
4. Read:
   - Gold
   - Elixir
   - Dark Elixir
   - Gold + Elixir total
5. Apply configurable thresholds. Defaults:
   - Gold: `500000`
   - Elixir: `500000`
   - Dark Elixir: `100`
   - Gold + Elixir: `1000000`
6. Skip opponents that do not satisfy the enabled threshold policy.
7. Scan the troop bar and choose the configured built-in or custom combo.
8. Determine a supported deployment direction and execute the combo.
9. Monitor battle completion and return home.
10. Increment the Main Village battle counter.
11. Evaluate the Main Village wall-upgrade policy.

All default thresholds are editable and persisted.

## 7. Builder Base Flow

1. Verify the Builder Base scene and enter matchmaking.
2. Scan available troops and the selected Battle Machine or Battle Copter.
3. Deploy the first-stage army and use abilities according to bounded timing rules.
4. Detect whether the second area opens.
5. On the second stage, rescan remaining troops, recompute deployment positions, deploy, and use the available ability.
6. Detect the final result and return to Builder Base.
7. Increment the Builder Base battle counter.
8. Evaluate the Builder Base wall-upgrade policy.

The target account has two Builder Base battle areas. A one-stage fallback remains safe: if no second-stage transition is detected, the engine completes the result flow without forcing extra actions.

## 8. Wall Upgrade Policy

Main Village and Builder Base each have an independent policy:

```text
enabled
after_attacks_enabled
after_attacks_count
when_resource_full_enabled
resource_mode = gold | elixir | both
selection = lowest_level
```

Trigger semantics are `OR`:

```text
trigger =
    (after_attacks_enabled AND attacks_since_upgrade >= after_attacks_count)
    OR
    (when_resource_full_enabled AND selected_resource_is_full)
```

Upgrade execution additionally requires:

- A free builder.
- A wall confidently identified as the lowest available level.
- Sufficient selected resource.
- A normal resource confirmation button.
- No gem button in the intended click region.

If any precondition fails, the engine skips the upgrade without blocking the selected attack mode. Counters reset only after a confirmed successful upgrade.

## 9. Deployment Combos

### 9.1 Built-in

Initial built-in compatibility covers the observed reference profiles:

- Dragon
- Super Dragon
- Electro Dragon

Each profile may provide coordinates for:

- Troops
- Balloons or auxiliary units
- Heroes
- Rage spells
- Freeze spells
- Four directions: `top_left`, `top_right`, `bottom_left`, `bottom_right`

### 9.2 Custom JSON

The custom-combo parser supports a bounded sequence of:

- `drop_troop`
- `drop_hero`
- `drop_spell`
- `delay`
- `use_ability`

Every combo is schema-validated before execution. Invalid troop names, negative delays, missing coordinate references, excessive action counts, or unsupported actions prevent the combo from starting and produce a clear validation error.

## 10. Clan Games

Clan Games follows the reference tool’s observed structure:

- Village selection: Main Village, Builder Base, or both.
- Task groups: loot, heroes, specific targets, troops, walls, spells, battle machines, and shared tasks.
- A user-editable excluded-task list.
- Detection of an already active task before accepting a new one.
- Selection only from enabled and supported task groups.
- Automatic navigation to the task’s required village.
- Task-specific army or machine preparation when supported.
- Progress and completion monitoring.
- Return to the Clan Games panel after completion.
- Bounded handling of failed, unsupported, or stale tasks.

The engine never accepts a task for which no implemented strategy and detector exist.

## 11. GUI Design

### 11.1 Header

- MuMu/ADB status
- Device endpoint
- Resolution
- Mode selector
- `Bắt đầu`, `Tạm dừng`, and `Dừng`

### 11.2 Navigation

- Tổng quan
- Làng chính
- Làng đêm
- Trò chơi Hội
- Combo
- Cài đặt

### 11.3 Main Village Page

- Editable resource thresholds with the approved defaults.
- Built-in/custom combo selection.
- Deployment timing controls.
- Independent automatic-wall checkbox.
- `Sau X trận` checkbox and value.
- `Khi đầy tài nguyên` checkbox.
- Gold, Elixir, or Both resource selector.
- Visible note that either enabled condition may trigger an upgrade.

### 11.4 Builder Base Page

- Two-stage attack and ability settings.
- Independent wall-upgrade settings identical in structure to Main Village.

### 11.5 Clan Games Page

- Allowed village selector.
- Task-group checkboxes.
- Excluded-task editor.
- Current task and progress.

### 11.6 Monitoring

- Latest emulator screenshot.
- Current state.
- Battle count.
- Farmed resources.
- Walls upgraded.
- Structured activity log.

The approved visual direction is a dark, compact CustomTkinter dashboard with clear status colors and no game artwork embedded in the application chrome.

## 12. Persistence

Suggested project-owned data layout:

```text
data/
  app.json
  devices/
    <device-id>.json
  combos/
    *.json
  runtime/
    <device-id>.json
logs/
diagnostics/
assets/
  templates/
  models/
  defaults/
```

- Configuration writes are atomic.
- Invalid files are backed up before defaults are restored.
- Runtime counters are separate from user configuration.
- Secrets are not required in version 1.
- Reference assets are copied into the new project with a provenance and hash manifest; runtime does not depend on the old installation directory.

## 13. Error Handling

- Every state has a timeout.
- Low-confidence detections do not produce input actions.
- ADB recovery tries reconnect and rediscovery before restarting the game.
- Unknown scenes trigger diagnostic capture and bounded Back/Home recovery.
- Game-process failure triggers a package relaunch.
- Repeated recovery failure stops the worker and leaves MuMuPlayer open.
- Pause and stop are cancellation-safe between ADB actions and combo steps.
- No blind clicks and no automatic gem spending.
- Diagnostic records include state, detection confidences, screenshot path, device endpoint, and recent actions.

## 14. Testing Strategy

### 14.1 Unit

- Configuration validation and migration.
- Wall-policy `OR` semantics.
- Per-village battle counters.
- Custom-combo schema and execution bounds.
- Coordinate normalization.
- State transitions and cancellation.

### 14.2 Offline Vision

- Fixture screenshots for every supported scene.
- Positive and negative template matches.
- OCR fixtures for resources and counters.
- Wall-level classification.
- Troop-bar detection.
- ONNX preprocessing and output interpretation.

### 14.3 Fake Device

- Fake ADB responses and screenshots.
- Disconnect, timeout, crash, unknown-scene, and recovery paths.
- Assertions that no action occurs below confidence thresholds.
- Assertions that gem-button regions are never selected.

### 14.4 MuMu Integration

Enable features incrementally:

1. Discover and connect.
2. Screenshot and coordinate validation.
3. Scene navigation.
4. Main Village matchmaking without deployment.
5. Main Village battle.
6. Builder Base stage one.
7. Builder Base stage two.
8. Independent wall upgrades.
9. Clan Games.
10. Long-running soak test.

Multi-instance execution begins only after one-instance soak tests are stable.

## 15. Acceptance Criteria for Version 1

- Connects to the current MuMuPlayer installation automatically or through manual endpoint fallback.
- Runs one selected mode without invoking the removed Smart mode.
- Main Village filters opponents using editable approved defaults and executes built-in or valid custom combos.
- Builder Base completes both areas when the second area is present.
- Main Village and Builder Base wall settings are independent.
- An enabled wall policy triggers on either configured condition.
- Only a free builder and normal resources may be used for wall upgrades.
- The lowest confidently recognized wall level is prioritized.
- Clan Games accepts only supported, enabled, non-excluded tasks.
- Pause and stop do not leave uncontrolled input running.
- Repeated unrecoverable errors stop safely with diagnostics.
- No dependency on C#, original executables, original `.pyd` modules, or the original license backend.

## 16. Delivery Sequence

1. Project foundation, configuration, logging, and asset manifest.
2. MuMu/ADB adapter and offline fake device.
3. Vision primitives and fixture corpus.
4. Main Village engine and built-in/custom deployment.
5. Builder Base two-stage engine.
6. Shared wall-upgrade engine.
7. Clan Games engine.
8. CustomTkinter GUI.
9. MuMu integration and soak testing.
10. Preparation for multi-instance workers in a later release.

