# Implementation roadmap
Core 16 weeks plus optional 4-week capstone; no schedule guarantee. Read the matching build and verification prompts in reference/CV101_PROMPT_PACKS.md before each week. Bootstrap is a prerequisite, not an extra curriculum month: initialize Git, inspect Python/Windows compatibility, provision local model, set up pytest, lint and synthetic fixtures. No live injection until safety acceptance.

| Task | Week | Deliverable | Exit evidence |
|---|---:|---|---|
| W01 | 1 | Frame inspector | ROI memory sharing, RGB channel order, clean exit |
| W02 | 2 | Telemetry HUD | actual mean/p95/p99, zero first dt handled |
| W03 | 3 | Threaded camera | unique frames, bounded latest slot, <0.2 ms target, disconnect/stop |
| W04 | 4 | Spatial filters | 200-frame means per kernel; compare against 3 ms budget |
| W05 | 5 | Classical HSV baseline | interactive thresholds and consented failure evidence |
| W06 | 6 | IoU/NMS lab | zero/identical/empty boxes, deterministic visualization |
| W07 | 7 | Landmark extractor | local model, 21×3 valid data, 300-frame profile |
| W08 | 8 | Hand normalization | synthetic translation/scale tolerance 1e-4; physical distance protocol |
| W09 | 9 | Trajectory and EMA | 20 s opt-in trace, seeded tremor, RMSE and lag |
| W10 | 10 | One Euro filter | reset, variable dt, attenuation and lag protocol |
| W11 | 11 | Five gestures | ambiguous NONE, margins, filtered pointer |
| W12 | 12 | Hysteresis and evaluation | 6×6 matrix, precision/recall/F1, flicker |
| W13 | 13 | Reliability FSM | fake-clock boundaries, one event, release, no unintended trigger |
| W14 | 14 | Foreground monitor/profiles | 150 ms polling, denied context safe, app mapping |
| W15 | 15 | Win32 dispatcher | ABI, partial failure, focus check, key cleanup, dry-run |
| W16 | 16 | MVP integration | supervised app switching, stop, 30 FPS, casual trial |
| W17 | 17 | Profiler and minimal HUD | 1000 frames, stage distributions, CPU usage |
| W18 | 18 | CLAHE and occlusion | low-light cost, no action on loss, re-entry safety |
| W19 | 19 | Ablation | same sessions across A/B/C, dry-run, CSV/charts |
| W20 | 20 | Calibration and packaging | validated settings, clean offline Windows executable |

Phase gates: W04 camera pipeline; W08 geometry; W12 filter/classifier; W16 integrated core MVP; W20 optional packaged research release. Each gate requires actual applicable tests and hardware evidence, not a calendar milestone. Weekly loop: study theory, inspect contracts, implement focused build, benchmark on webcam, verify on Friday, document failures and next steps. Source uses a 28 FPS / 0.5 ms phase-one smoke gate, not a substitute for the 30 FPS / 0.2 ms target. Escalate hardware limitations instead of changing targets silently.
