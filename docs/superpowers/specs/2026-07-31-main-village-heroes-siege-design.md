# Main Village Hero and Siege Deployment Design

## Goal

Make the built-in Main Village attack programs deploy every currently available hero and the selected siege machine before continuing to spells.

## Root causes

The current hero allowlist uses glowing `g*.png` templates. On the captured MuMu battle bar these score only 0.32–0.44 against the configured 0.85 threshold, while the ordinary templates `q.png`, `ht.png`, `r.png`, and `k.png` score 0.98–0.99. The executor therefore treats the optional all-heroes action as empty and silently skips it.

The Python deployment schema has no siege action. Consequently, the built-in `electro_dragon` program cannot request siege deployment even though the original tool has `drop_siege` support and the project already owns ordinary siege templates.

## Design

`MainVillageAssetRegistry` will expose two explicit allowlists:

- Main Village hero battle-bar templates: `q.png`, `qg.png`, `k.png`, `r.png`, `dragon_duke.png`, and `ht.png`.
- Siege battle-bar templates: `wall_wrecker.png`, `battle_bimp.png`, `stone_slammer.png`, `siege_barracks.png`, `log_launcher.png`, `flame_flinger.png`, `battle_drill.png`, `troop_launcher.png`, and `sky_wagon.png`.

The deployment model will add `DropSiegeAction` with discriminator `drop_siege`. It accepts `siege_name="all"` to mean “the selected siege visible on the battle bar”, or one allowlisted PNG filename for custom programs. It uses an existing deployment coordinate reference; built-in programs deploy it at `@heroes`, matching the same safe edge points used for heroes.

`DeploymentExecutor` will resolve all-siege actions only from the siege allowlist. Missing siege is optional, like missing all-hero slots, because an account may attack without one. A detected siege is selected and deployed once. Named siege actions remain fail-closed when the named template is missing or is not in the siege allowlist.

Every built-in Main Village program that has `@heroes` coordinates will append the optional siege action immediately after the all-heroes action. No coordinate file or UI setting is added.

## Safety and logging

The existing 0.85 template threshold, bottom-bar-only search, gem exclusions, coordinate scaling, cancellation checkpoints, and bounded swipe discovery remain unchanged. No arbitrary screen coordinate is introduced. Existing controller logs continue to show the deployment phase; deployment errors retain fail-closed behavior.

## Verification

Automated tests will cover the corrected hero allowlist, siege schema validation, built-in program ordering, template ownership validation, successful siege selection/deployment, optional absence, and rejection of a named non-siege template. The complete test suite, formatter/linter, and type checker must pass.
