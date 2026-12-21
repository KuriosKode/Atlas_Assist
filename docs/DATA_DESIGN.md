# Local data design (database equivalent)
ATLAS-Assist is a local real-time system. No relational database is justified by the supplied requirements. Runtime data is ephemeral; only configuration and explicitly consented research evidence are persisted.
| Record | Fields / constraints | Lifetime |
|---|---|---|
| CameraFrame | frame_id increasing, monotonic timestamp, BGR/RGB uint8 H×W×3; same geometry | latest frame only |
| HandLandmarks | frame_id, timestamp, detected, handedness, confidence, coords_norm 21×3 float32 or null | per frame |
| NormalizedHandFeatures | timestamp, rel_coords 21×3, palm_scale > epsilon, finger angles, pinch ratio | per frame |
| GesturePrediction | timestamp, enum, heuristic confidence 0–1, pointer_xy | per frame |
| StateSnapshot | state, active gesture, gate/persistence progress 0–1, optional triggered action | latest |
| OSContext | exe_name, window_title, hwnd; proposed pid and observed_at | latest; title not logged by default |
| ActionIntent (proposed) | event ID, source frame, created_at, target identity, semantic action | bounded until dispatch |
| DispatchResult (proposed) | event ID, dry_run/sent/blocked/partial/error, accepted count, reason | bounded UI history |
| AtlasConfig | schema version, camera, filter, FSM thresholds, UI mode | local JSON |
| Profile | schema version, executable, gesture to allowlisted action | local JSON |
| Benchmark manifest | run ID, commit, CPU, OS, versions, model hash, seed, condition, protocol | explicit research export |
| Trajectory CSV | relative time, anonymized session, x/y/z, label, condition | opt-in only |

Coordinates: MediaPipe image x/y normalized, z relative depth not guaranteed [0,1]; image coordinates are not metric 3D. Approve aspect correction/world-coordinate strategy before interpreting angles or physical invariance. Validate finite values; reject degenerate geometry. No implicit missing-to-zero. Config writes temp file + flush + atomic replace; invalid config disables live operation. Keep user settings outside source tree; never commit recordings, identifying titles, images or secrets. Retention/deletion policy requires approval before participant data collection.
