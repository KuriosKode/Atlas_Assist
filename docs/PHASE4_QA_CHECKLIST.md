# Phase 4 Manual QA Checklist — 4-Month ATLAS-Assist Core Demo

Run the live application in safe dry-run mode first:

```powershell
.\.venv\Scripts\python.exe -m atlas_assist.main_atlas --dry-run
```

Then verify live OS dispatch (with `--dry-run` removed) across target apps:

```powershell
.\.venv\Scripts\python.exe -m atlas_assist.main_atlas
```

## 1. Midas Touch & Engagement Gate Checks
- [ ] **IDLE Safety**: Wave hand freely (`OPEN_PALM`, `INDEX_POINT`, `THUMB_INDEX_PINCH`, `VICTORY_V`) in front of the webcam for 30+ seconds while `IDLE` (Slate Gray badge). Confirm **0** actions are dispatched.
- [ ] **500 ms Engagement Gate**: Hold `CLOSED_FIST` for 500 ms. Confirm the `GATE 500ms` bar fills smoothly and the state transitions `IDLE` → `ARMED` (Amber badge).
- [ ] **Disarm & Auto-Idle**: Hold `CLOSED_FIST` again for 500 ms (after releasing) to confirm `ARMED` → `IDLE`. Re-arm and drop hand out of frame for 8 seconds to confirm `auto_idle_timeout_s` returns to `IDLE`.

## 2. Temporal Persistence & Cooldown Checks
- [ ] **Spasm Rejection**: Perform brief (< 100 ms) flicks of `INDEX_POINT` while `ARMED`. Confirm `HOLD 160ms` resets without firing.
- [ ] **Single-Edge Actuation & 500 ms Cooldown**: Hold `INDEX_POINT` for > 160 ms. Confirm `ACTUATED` (Emerald Green) flashes for 1 frame, transitions to `COOLDOWN` (Cyan), and blocks rapid repeat triggers for 500 ms.

## 3. Active OS Context Switching Checks (`--dry-run` then Live)
- [ ] **Chrome (`chrome.exe`)**: Focus Google Chrome and verify `APP: chrome.exe` appears on the StatusOverlay:
  - `INDEX_POINT` → Scroll Down (`PageDown`)
  - `VICTORY_V` → Scroll Up (`PageUp`)
  - `THUMB_INDEX_PINCH` → Left Click
  - `OPEN_PALM` → Browser Back (`Alt+Left`)
- [ ] **PowerPoint (`powerpnt.exe`)**: Focus PowerPoint Slideshow and verify `APP: powerpnt.exe`:
  - `INDEX_POINT` → Next Slide (`Right`)
  - `VICTORY_V` → Previous Slide (`Left`)
  - `THUMB_INDEX_PINCH` → Start/Advance (`Space`)
  - `OPEN_PALM` → Black Screen Toggle (`B`)
- [ ] **VLC (`vlc.exe`)**: Focus VLC Media Player and verify `APP: vlc.exe`:
  - `OPEN_PALM` → Play/Pause (`Space`)
  - `INDEX_POINT` → Volume Up (`Ctrl+Up`)
  - `VICTORY_V` → Volume Down (`Ctrl+Down`)
  - `THUMB_INDEX_PINCH` → Seek Forward (`Alt+Right`)

## 4. Performance & Clean Shutdown Checks
- [ ] **Throughput**: Confirm live `FPS >= 30.0` on the StatusOverlay.
- [ ] **Clean Exit**: Press `ESC`, `q`, or `Ctrl+C` and confirm the process exits immediately with zero hung threads.
