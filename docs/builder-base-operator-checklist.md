# Builder Base: one-battle operator gate

Builder Base has deterministic offline replay coverage, but a live Builder
Base battle has **not** been validated. Complete this gate manually before
requesting continuous runs. The final diagnostic action is read-only: it may
capture a screenshot, but it must not tap, swipe, or launch the game.

1. Open MuMuPlayer and manually enter Builder Base Home.
2. Run `.\.venv\Scripts\python.exe -m autococ --diagnose` and inspect that the saved screenshot shows Builder Base Home recognition before proceeding.
3. Keep **Số trận mỗi lần chạy = 1**.
4. Explicitly arm **Cho phép thao tác trực tiếp (cho phép chạm/vuốt)** only after steps 1–3 are satisfactory.
5. Watch the complete sequence: Home → Find Now → stage one deployment → ability → optional stage two → result → Home.
6. Stop immediately on any incorrect center; keep the diagnostic screenshot and runtime diagnostics for investigation. Do not retry with live input until the mismatch is understood.
7. Set **Số trận mỗi lần chạy = 0** only after the one-battle gate succeeds.

## Scope boundary

Builder wall execution and Clan Games are not implemented. There is no Smart
mode, automatic village switching, or unattended live-battle validation in
this release.
