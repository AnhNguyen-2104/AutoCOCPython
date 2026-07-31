# Main Village All-Spells, Hero Abilities, and Session Loot Design

## Goal

Make Main Village farming consume every available spell, activate every deployed and
still-active hero once after a two-second delay, report actual loot accumulated during
the current run, and replace the numeric run-limit control with a one-battle checkbox.

The implementation remains Python-native. It reuses the sample tool's project-owned
templates and reproduces its re-scan behavior, but it does not import or execute the
sample tool's compiled `.pyd` modules.

## Confirmed Problems

The built-in deployment catalog currently emits only two named spell actions:
`no.png` (Rage) and `bang.png` (Freeze). The supplied live screenshot contains an
active `haste_spell.png` slot with quantity `x2`; offline template matching finds that
slot at 0.9987 confidence. Because Haste is not part of the built-in action list, it is
left on the battle bar.

The sample tool's `custom_deploy.pyd` strings show the intended behavior: re-scan the
battle bar, enumerate active spell slots and quantities, deploy them, and support a
`use_ability` action. We will reproduce that observable behavior using readable Python
and the copied templates.

The Main Village engine already supports continuous execution when
`max_battles_per_run == 0`. The current UI defaults the numeric field to `1`, which is
why a run stops after one returned-home transition. The state machine does not need a
second looping implementation.

Finally, current resource OCR reads only an opponent's available loot before battle.
That value is not the amount actually collected, so it must never be used as the
session-earned total.

## Scope

This change covers built-in Main Village attacks and their application UI:

- dynamic deployment of every recognized active spell;
- one hero-ability activation pass two seconds after spell deployment;
- actual result-screen Gold, Elixir, and Dark Elixir totals for the current run;
- a checkbox that selects one battle or continuous execution;
- Vietnamese operational logging for these behaviors.

Builder Base behavior, Clan Games selection, wall-upgrade policy, opponent threshold
selection, and user-authored custom combo semantics remain unchanged unless a custom
combo explicitly uses the existing `use_ability` action.

## Reused Sample Data

The spell allowlist is project-owned and consists of the templates already copied from
the sample tool:

- `totem.png`
- `bang.png`
- `no.png`
- `dongdat.png`
- `hoisinh.png`
- `frost_spell.png`
- `healing_spell.png`
- `lightning_spell.png`
- `earthquake_spell.png`
- `haste_spell.png`
- `clone_spell.png`
- `invis_spell.png`
- `poison_spell.png`
- `bat_spell.png`
- `skeleton_spell.png`
- `jump_spell.png`
- `overgrownth_spell.png`

Where a matching `_click.png` file exists, it may be used to recognize the selected
state. Duplicate aliases or templates that resolve to the same battle-bar center are
deduplicated before input.

The implementation will expose the allowlist through
`MainVillageAssetRegistry.deployment_spell_templates()` rather than scanning arbitrary
files at runtime. This preserves the existing project-owned-template boundary.

## Deployment Program

`DropSpellAction.spell_name` will accept the sentinel value `"all"`, matching the
existing `"all"` convention for heroes and siege machines. Built-in Main Village
programs will emit this order:

1. troop actions;
2. one all-siege action;
3. one all-heroes action;
4. one all-spells action;
5. a 2,000 millisecond cancellation-aware delay;
6. one all-heroes `use_ability` action.

Named spell actions used by custom combos remain valid and retain their configured
coordinates.

For the all-spells action, Rage remains associated with `@rage` and Freeze remains
associated with `@freeze`. Freeze-family templates (`bang.png` and
`frost_spell.png`) use `@freeze` when that coordinate set exists. Every other spell
uses `@rage`. Target points are consumed cyclically so multiple copies of a spell can
be deployed without inventing coordinates or clicking outside the validated program.

## Dynamic Spell Re-scan

All-spells deployment is sequential and screenshot-driven rather than precomputing
spell centers from the frame captured before troops leave the bar:

1. Validate the frame, spell allowlist, `@rage`, optional `@freeze`, viewport bounds,
   and gem exclusions before the first spell input.
2. Capture and decode a fresh battle frame.
3. Match allowlisted spell templates only within the bounded bottom-bar region.
4. Treat a matched card as active only when its matched rectangle contains a minimum
   colored-pixel fraction; a grey `x0` card is not active even if normalized template
   correlation remains high.
5. Choose active slots deterministically from left to right, select one, tap one
   validated target, wait for the UI to update, and capture again.
6. Continue until no active spell slot remains.

The active-card classifier uses HSV saturation so it distinguishes the live screenshot's
colored Haste card from depleted grey Rage/Freeze cards. Its thresholds are constants
covered by colored/grey fixture tests, not hidden magic values.

The loop has a hard ceiling of 20 spell drops per battle. A capture/decode failure,
ambiguous active slot, invalid point, or still-active spell after the ceiling produces
a Vietnamese error event and `DeploymentSafetyError`; the executor never continues by
guessing. Cancellation checkpoints remain before every capture, wait, and input.

## Hero Ability Activation

The executor records the centers of hero cards that were actually selected and deployed.
After all spell slots are depleted, the explicit `delay` action waits exactly 2.0
seconds through the cancellation token.

Before activating abilities, the executor captures a fresh frame and checks each recorded
hero card rectangle. A grey/dead/unavailable card is skipped. Every card still classified
as active is tapped once, from left to right, with the existing 120 millisecond inter-input
pacing. No hero is tapped twice and no hero that was not deployed by the program is added
by inference.

The observer publishes the start and completion of the ability pass plus the number of
heroes tapped or skipped.

## Actual Result Loot and Session Totals

Opponent `Available Loot` remains used only by the opponent-selection policy.

A result-specific reader will determine actual Gold, Elixir, and Dark Elixir from the
confirmed Main Village result frame. It will anchor the three reads to project-owned
resource icon templates in the result panel and reuse the existing digit-template OCR
pipeline. Reads are accepted only when all three values are present, non-negative, and
meet the result-resource confidence gate.

The Main Village engine owns an in-memory session accumulator initialized to zero at the
start of every `run()` call. After a confirmed result and before tapping Return Home:

- a trusted result is added to the accumulator;
- a `session_loot_updated` event carries the cumulative Gold, Elixir, Dark Elixir, and
  completed-battle count;
- an unreadable result publishes a warning and contributes nothing rather than using
  available-loot estimates.

The UI displays only cumulative values for the current run. It resets the display when a
new Main Village run starts. The existing activity log writes the cumulative values after
each readable result, so the total is visible in the application and persisted log.

## One-Battle Checkbox

The numeric `Số trận mỗi lần chạy (0 = liên tục)` entry will be replaced by a checkbox
labeled `Chỉ chạy 1 trận rồi dừng`.

- checked maps to `max_battles_per_run = 1`;
- unchecked maps to `max_battles_per_run = 0` and therefore continuous execution;
- the default is unchecked (`0`);
- an existing persisted positive value is shown as checked and is normalized to `1` when
  the checkbox is saved;
- the configuration field remains an integer for backward compatibility with stored
  configuration and the engine factory.

After a battle, the existing state machine performs: confirmed result, session-loot
update, Return Home, army check, matchmaking, and the next battle. The Stop button uses
the existing cancellation path and must interrupt waits and the continuous loop without
blocking the UI.

## Logging

Vietnamese activity entries will include:

- spell re-scan started;
- each detected spell name and current deployment number;
- all spell slots depleted, including the total spell drops;
- two-second hero-ability wait;
- number of hero abilities activated and number skipped;
- actual session totals after each readable result;
- a warning when actual result loot cannot be read;
- whether the run is one-battle or continuous when it starts.

Raw OpenCV, OCR, ADB, or template exception text is not exposed as a user-facing action
instruction. Diagnostic causes remain chained for logs and tests.

## Testing and Acceptance

Automated tests will cover:

- the complete 17-template spell allowlist and project-owned loading;
- `spell_name="all"` schema validation and built-in action order;
- an active Haste `x2` card being tapped twice until grey while already-grey spell cards
  are ignored;
- deterministic deduplication of aliases and left-to-right spell order;
- Rage/Freeze target selection and default `@rage` targeting for all other spells;
- the 20-drop ceiling, capture/decode failures, unsafe points, and cancellation;
- exactly 2.0 seconds before one tap per deployed, still-active hero;
- result-resource success, low-confidence rejection, and no available-loot fallback;
- per-run cumulative totals and reset on a new run;
- checked checkbox mapping to `1`, unchecked mapping to `0`, and unchecked default;
- a completed battle returning home and beginning the next cycle when unchecked;
- Vietnamese application/file log formatting.

The full test suite, Ruff, mypy, and `git diff --check` must pass. A live MuMu acceptance
run must then confirm Haste reaches `x0`, each living hero is activated once after the
two-second wait, actual result loot is added to the displayed total, and the bot begins
the next battle when the checkbox is unchecked.

