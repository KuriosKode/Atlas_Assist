# Internal API contracts — no HTTP service
These are Python interfaces, not REST endpoints. Source dataclasses are preserved; proposed additions are marked. See reference/contracts.py for syntax-level types. No implementation or runtime validation is claimed.
| Interface | Input | Output / failure |
|---|---|---|
| ThreadedCamera.read_latest | last_seen_id=-1 | CameraFrame or None; no duplicate, nonblocking target |
| ThreadedCamera.stop | none | releases resources or explicit shutdown fault |
| LandmarkExtractor.process | CameraFrame | HandLandmarks; invalid observation detected=false |
| OneEuroFilterND.filter | ndarray, timestamp | filtered array; reject nonfinite/stale input; reset on loss |
| HandNormalizer.extract | HandLandmarks | NormalizedHandFeatures or None for invalid geometry |
| GestureClassifier.predict | features, filtered_coords | GesturePrediction; ambiguous NONE |
| ReliabilityStateMachine.update | prediction, hand_detected | StateSnapshot; action only on transition |
| OSContextMonitor.get_context | none | OSContext; unknown context not authorized |
| ActionDispatcher.dispatch | gesture, context, dry_run | source string; proposed structured result and intent gate needed before live use |
| StatusOverlay.render | immutable snapshot | presentation only; no input injection |

## Action mapping (source, pending live verification)
| Gesture | Chrome | PowerPoint | VLC |
|---|---|---|---|
| CLOSED_FIST | engage/disengage | engage/disengage | engage/disengage |
| INDEX_POINT | PageDown | Right | Ctrl+Up |
| VICTORY_V | PageUp | Left | Ctrl+Down |
| THUMB_INDEX_PINCH | left click | Space | Alt+Right |
| OPEN_PALM | Alt+Left | B | Space |
| NONE | no action | no action | no action |

Cursor movement is separate from discrete actions and requires its own armed/freshness/focus gate; source does not specify when movement is enabled. Default profile proposed no-op until approved. No arbitrary scan codes from untrusted config. Win32 adapter must verify ABI on actual x64 Windows, use correct pointer-sized fields and return counts; do not label SendInput as hardware-origin input. It synthesizes OS input and may be blocked by UIPI. A successful API return is not proof the target app performed the intended action.

## Error contract
Use explicit reason codes: CAMERA_LOST, INVALID_LANDMARKS, STALE_FRAME, INVALID_PROFILE, NOT_ARMED, FOCUS_CHANGED, UNKNOWN_TARGET, DRY_RUN, INPUT_PARTIAL, INPUT_FAILED, STOPPED. No automatic retry of uncertain side effects. UI shows observed outcome, not inferred success. Proposed live CLI `--live` is mutually exclusive with `--dry-run`; default dry-run. `--headless` live requires independent stop/state indicator. Keep source flags `--min-cutoff`, `--beta`, `--calibrate` (capstone), `--minimal-hud` (capstone).
