# Builder Base: one-battle operator gate

Builder Base has deterministic offline replay coverage, but a live Builder
Base battle has **not** been validated. Complete this gate manually before
requesting continuous runs. The final diagnostic action is read-only: it may
connect, capture a screenshot, and run Builder vision. It must not tap, swipe,
send a key/Back action, launch the game, or save configuration.

1. Open MuMuPlayer and manually enter Builder Base Home.
2. Confirm the MuMuPlayer framebuffer is exactly `1600x900`. Other decoded frame sizes are rejected before Builder input.
3. Run `.\.venv\Scripts\python.exe -m autococ --diagnose`. Inspect both the saved screenshot and the printed `scene`, `confidence`, `required_center`, and `confirmed` fields. Proceed only when the command exits zero with Builder Home confirmed and a valid required center.
4. If diagnose exits nonzero or reports an unknown/low-confidence scene or no required center, keep live input disarmed and investigate the screenshot.
5. Keep **Số trận mỗi lần chạy = 1**.
6. Explicitly arm **Cho phép thao tác trực tiếp (cho phép chạm/vuốt)** only after steps 1–5 are satisfactory.
7. Watch the complete sequence: Home → Find Now → stage one deployment → ability → optional stage two → result → Home. The configured first delay and maximum ability-use count are a single budget for the entire battle; they do not restart at stage two.
8. Stop immediately on any incorrect center; keep the diagnostic screenshot and runtime diagnostics for investigation. Do not retry with live input until the mismatch is understood.
9. Set **Số trận mỗi lần chạy = 0** only after the one-battle gate succeeds.

## Scope boundary

Builder wall execution and Clan Games are not implemented. There is no Smart
mode, automatic village switching, or unattended live-battle validation in
this release.
