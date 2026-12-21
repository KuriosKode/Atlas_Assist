# Product requirements — ATLAS-Assist v1.0
## Vision
Enable users with motor impairments to interact with selected Windows applications using low-strain hand gestures and a commodity webcam, entirely offline. Research goal: evaluate whether adaptive filtering and deliberate engagement reduce unintended actions while retaining responsiveness. This is an assistive research prototype, not a clinically validated medical device or replacement for other accessible input methods.

## Personas and scope
Primary: user with limited motor control who can perform some or all proposed gestures. Secondary: caregiver/research facilitator configuring a session; developer evaluating algorithms. Do not assume all users can make a fist or maintain arm posture. Provide pause/exit independent of gestures; allow non-gesture assistance. Core MVP covers Chrome, PowerPoint, VLC and safe default behavior; capstone adds low-light enhancement, profiling, ablation, calibration and packaging. Out of scope: cloud, mobile, multi-hand, general sign language, diagnosis, arbitrary app automation, GPU requirement.

## Requirements
| ID | Requirement | Priority / acceptance |
|---|---|---|
| PR-01 | Local webcam capture, 640×480 nominal, mirrored option | P0; actual resolution/FPS reported; release camera on exit |
| PR-02 | Latest-only asynchronous camera | P0; unique frame IDs; <0.2 ms retrieval target under 22 ms simulated load |
| PR-03 | Single-hand MediaPipe, 21 landmarks | P0; valid 21×3 float32 or detected=false; local model |
| PR-04 | Wrist-centered palm-scale normalization, curls and pinch | P0; synthetic invariance within 1e-4; physical ±3% target needs protocol |
| PR-05 | One Euro adaptive filter and reset | P0; dwell jitter reduction >75%, ramp lag <25 ms source targets, verify protocol |
| PR-06 | Five gestures + NONE and hysteresis | P0; ≥95% gesture accuracy target, report per-class metrics and NONE separately |
| PR-07 | Engagement/persistence/cooldown FSM | P0; 500/160/500 ms nominal; one event per deliberate gesture; no early firing |
| PR-08 | Foreground application monitor | P0; 150 ms polling nominal; validated current target before action |
| PR-09 | Native Win32 input with app profiles | P0; dry-run by default; checked input result; no live action on unknown target |
| PR-10 | HUD with status, gate progress, app and last result | P0; visible pause, tracking loss and dry-run/live states |
| PR-11 | CPU throughput | P0; sustained ≥30 distinct processed frames/s on declared reference CPU and camera; processing target ≤33.3 ms, pre-dispatch ≤25 ms |
| PR-12 | Reliability | P0; zero unintended actions observed in defined 10-minute casual trial; not a universal guarantee |
| PR-13 | Calibration and profile settings | P1 capstone; validated local settings; keyboard accessible; no dispatch while calibrating |
| PR-14 | Conditional CLAHE and occlusion hardening | P1 capstone; measure cost and recognition tradeoff |
| PR-15 | Ablation and reproducible thesis outputs | P1 capstone; raw, filter-only, full pipeline on identical recordings; no actual input in baseline conditions |
| PR-16 | Standalone Windows executable | P1 capstone; runs offline on clean supported Windows without installed Python |
| PR-17 | Data privacy and stop controls | P0; no default recording; independent stop; safe failure and cleanup |

## Success criteria
Complete camera-to-dry-run flow, then supervised app switching and actual harmless input, with measured throughput and false-trigger results. All critical safety tests pass. Quantitative thresholds are proposed from source, not measured claims. User evaluation must be voluntary and accessible with breaks and opt-out; synthetic results cannot establish clinical benefit.
