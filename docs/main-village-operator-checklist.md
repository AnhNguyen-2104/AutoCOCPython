# Main Village operator checklist

Use this checklist for the first live validation of a Main Village run. The
automation is usable only while a process-verified MuMuPlayer session is
connected and **Cho phép thao tác trực tiếp (cho phép chạm/vuốt)** has been
explicitly armed.

1. Open MuMuPlayer and Clash of Clans at the Main Village home screen.
2. Connect through the verified **Thiết bị MuMuPlayer** dropdown.
3. Leave **Cho phép thao tác trực tiếp** unchecked and verify the screenshot,
   detected scene, and matched centers. This is the read-only stage.
4. Check live input and run one battle with `max_battles=1`. The current
   dashboard composition stops after one confirmed returned-home cycle, which
   is the required one-battle validation gate.
5. Verify, in order: Attack, Find a Match, loot reading, skip/accept,
   deployment, battle result, and Return Home.
6. Stop immediately if any matched center is incorrect. Keep MuMuPlayer open
   and retain the diagnostic screenshot and logs; do not retry with live input
   until the detection issue is understood.
7. Only after the one-battle gate passes, set **Số trận mỗi lần chạy** to `0`
   and start again to enable continuous farming. Any positive value remains a
   bounded run of that many battles.

Before a live run, a read-only preflight is available:

```powershell
.\.venv\Scripts\python.exe -m autococ --diagnose `
  --diagnostic-output diagnostics\main-village-preflight.png
```

Check that the output PNG is `1600x900` and that diagnostics sent no tap,
swipe, or package-launch command.

## U2 live verification

1. Select the verified MuMu endpoint and connect.
2. Open Clash of Clans at the Main Village home screen.
3. Start one Main Village battle with direct control enabled.
4. Confirm the log order: zoom started, zoom completed, troops, siege, heroes, spells.
5. Confirm the camera is fully zoomed out before the first troop leaves the battle bar.
6. Confirm troops, siege and available heroes leave the bar; spell targets remain inside the base.
7. Press Stop during a later run and confirm no new pinch or tap is sent.

## Not enabled in this milestone

- Builder Base automation
- Wall execution or upgrades (wall settings are persisted only)
- Clan Games automation

Do not treat any of these as armed or operational until their later plans are
implemented and independently validated.
