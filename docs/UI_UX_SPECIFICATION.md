# UI/UX design specification
Design for low strain and clear safety feedback. Local desktop UI; no school-management branding. Proposed neutral slate/navy surfaces, amber armed, green actuated, cyan cooldown, red fault; always pair color with text/icon. 16px default text, scalable to 200%, high contrast, large controls (44px preferred), visible focus, keyboard navigation, reduced motion. No decorative live preview required in headless operation. OpenCV HUD is not assumed screen-reader accessible; expose essential states via accessible native controls where supported and test with NVDA.

| ID | Screen or state | Components and actions | Acceptance |
|---|---|---|---|
| UI01 | Startup/preflight | camera selector, model check, dry-run label, start | missing assets prevent live mode |
| UI02 | Camera inspector | 2×2 BGR/ROI/Hue/Value diagnostic grid | correct labels and exit |
| UI03 | Telemetry demo | FPS, latency, resolution, simulated delay | actual values, no fake FPS |
| UI04 | Tracking preview | landmarks, detection, hand identity | no skeleton when not detected |
| UI05 | Filter tuning lab | cutoff/beta trackbars, raw/filtered traces | changes visible, no live injection |
| UI06 | Main workspace | preview, state, gate and persistence bars, app, last command, FPS, pause/stop | dry-run default; accessible independent stop |
| UI07 | Paused/lost tracking | reason, recovery instructions, resume | no automatic action upon recovery |
| UI08 | Focus change/unsupported app | target, blocked status | no stale commands |
| UI09 | Minimal HUD | state, mode, app, stop affordance | visible in live mode or live mode prohibited |
| UI10 | Calibration panel (optional) | cutoff 0.3–3 Hz, beta 0–0.15, dwell/cooldown 300–800 ms, camera and mirror | validate, preview dry-run, save/cancel |
| UI11 | Profile review (proposed) | read-only mapping table and target | no arbitrary macros |
| UI12 | Evaluation lab | prompted label, countdown, consent, export | dry-run, explicit recording |
| UI13 | Error/shutdown | reason, safe retry/exit | no misleading success |

## Interaction journey
Start → preflight → dry-run preview → deliberate arm → persistent gesture → single event → cooldown + release → armed. Pause/stop available throughout. Calibration pauses dispatch, previews changes, validates and saves atomically; cancel restores prior settings. Loss/fault disables input, exposes recovery and requires safe re-engagement per approved policy. Do not force a user to perform a gesture to exit. Provide alternative keyboard or facilitator operation and rest breaks.

## Suggested wireframe
![Main workspace concept](assets/atlas-workspace.svg)
This is a schematic, not a screenshot or implementation. Numeric labels are illustrative placeholders. Keep the source HUD state names IDLE, ARMED, ACTUATED, COOLDOWN; operational status (paused, lost, fault) is separate from FSM state. Do not show a successful action when merely recognized or queued. Test focus order, contrast, zoom, keyboard stop, no hover-only controls, low resolution and screen-reader behavior. Tkinter calibration is optional week 20; no additional GUI framework without justification.
