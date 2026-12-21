# Software test plan
Risk-based continuous verification. Use pytest for pure logic and fake clocks; synthetic NumPy fixtures for geometry; fake capture, focus and dispatcher adapters for failure tests; real Windows camera and supervised harmless applications for final evidence. No actual injection in CI. Test on declared reference CPU, webcam and Windows build; record Python, dependency versions, model checksum, resolution, lighting, duration, commit and configuration. No fabricated data or test results.

| Test ID | Scenario / expected behavior | Status |
|---|---|---|
| SEN-T01 | ROI shape and memory sharing | Passed (W01 pytest + live CAP_DSHOW 640x480) |
| SEN-T02 | RGB conversion no mutation | Passed (W01 pytest + live UI02 2x2 grid) |
| SEN-T03 | camera fallback actual resolution | Passed (W01 adapter pytest + live 640x480) |
| SEN-T04 | unique frame IDs | Passed (W03 pytest + live MSMF/DSHOW benchmark, 0 duplicates) |
| SEN-T05 | read latency under load | Passed (W03 live 0.0069 ms mean / 0.0146 ms p95 under 22 ms load) |
| SEN-T06 | disconnect bounded retry | Passed (W03 pytest bounded retry -> CAMERA_LOST + stale cleared) |
| SEN-T07 | stop closes handle | Passed (W01–W03 handle release + hung-driver STOP_TIMEOUT verified) |
| SEN-T08 | no dangling owned workers | Passed (W03 pytest + live benchmark dangling_threads=0) |
| SEN-T09 | immutable buffer ownership | Passed (W03 writeable=False + driver ring-buffer overwrite immunity) |
| SEN-T10 | invalid frames blocked | Passed (W01–W03 tensor & producer invalid-frame guards verified) |
| GEO-T01 | 21×3 finite shape | Not run |
| GEO-T02 | no-hand observation | Not run |
| GEO-T03 | zero palm scale rejected | Not run |
| GEO-T04 | translation invariance | Not run |
| GEO-T05 | uniform scale invariance | Not run |
| GEO-T06 | straight angle convention | Not run |
| GEO-T07 | pinch ratio | Not run |
| GEO-T08 | aspect/depth protocol physical test | Not run |
| FIL-T01 | first sample | Not run |
| FIL-T02 | nonmonotonic timestamp | Not run |
| FIL-T03 | variable sample period | Not run |
| FIL-T04 | reset after loss | Not run |
| FIL-T05 | 5 Hz RMSE reduction | Not run |
| FIL-T06 | rapid ramp lag | Not run |
| FIL-T07 | NaN rejection | Not run |
| FIL-T08 | no alias mutation | Not run |
| GST-T01 | five gesture labels | Not run |
| GST-T02 | NONE ambiguity | Not run |
| GST-T03 | pinch entry/exit hysteresis | Not run |
| GST-T04 | curl deadband | Not run |
| GST-T05 | reset after tracking loss | Not run |
| GST-T06 | 6×6 confusion matrix | Not run |
| GST-T07 | per-class metrics | Not run |
| GST-T08 | no test-session tuning leakage | Not run |
| FSM-T01 | 80 ms spasm no action | Not run |
| FSM-T02 | 499 ms fist no arm | Not run |
| FSM-T03 | 500 ms arm | Not run |
| FSM-T04 | held fist no repeated toggle | Not run |
| FSM-T05 | 159 ms persistence no fire | Not run |
| FSM-T06 | 160 ms exactly one event | Not run |
| FSM-T07 | 500 ms cooldown | Not run |
| FSM-T08 | held action requires release | Not run |
| FSM-T09 | 8 s timeout | Not run |
| FSM-T10 | tracking loss suppresses action | Not run |
| FSM-T11 | stale observation blocked | Not run |
| FSM-T12 | focus change disarms | Not run |
| FSM-T13 | stop overrides all states | Not run |
| FSM-T14 | 10 min casual trial | Not run |
| OS-T01 | unknown process safe | Not run |
| OS-T02 | access denied safe | Not run |
| OS-T03 | focus change before dispatch | Not run |
| OS-T04 | invalid profile rejected | Not run |
| OS-T05 | 64-bit ABI size check | Not run |
| OS-T06 | extended-key flags | Not run |
| OS-T07 | partial SendInput result | Not run |
| OS-T08 | release owned keys | Not run |
| OS-T09 | UIPI failure no bypass | Not run |
| OS-T10 | dry-run no OS calls | Not run |
| OS-T11 | no replay after uncertain delivery | Not run |
| OS-T12 | cursor margin mapping | Not run |
| OS-T13 | multi-monitor scope approved | Not run |
| UI-T01 | dry-run visible | Not run |
| UI-T02 | keyboard stop | Partial (W01 q/ESC passed; W16 live stop pending) |
| UI-T03 | pause blocks action | Not run |
| UI-T04 | loss visible | Not run |
| UI-T05 | no fake success | Not run |
| UI-T06 | calibration cancel | Not run |
| UI-T07 | invalid configuration rejected | Not run |
| UI-T08 | zoom and contrast | Not run |
| UI-T09 | screen reader manual review | Not run |
| PERF-T01 | unique FPS sustained | Partial (MSMF producer 29.94 FPS; VFR burst drops -> 19.95 FPS latest-only under 22 ms load, `HW-OBS-002`) |
| PERF-T02 | stage mean/p95/p99 | Partial (W02–W03 telemetry/retrieval percentiles passed; W17 full pipeline pending) |
| PERF-T03 | retrieval latency | Passed (W03 live read_latest 0.0069 ms mean / 0.0146 ms p95 / 0.0201 ms max < 0.2 ms) |
| PERF-T04 | HUD overhead | Partial (warm-CPU pytest <0.5 ms passed; cold-DMA 10 Hz live copy+draw 1.52 ms mean) |
| PERF-T05 | CPU and memory over long run | Not run |
| PERF-T06 | headless comparison | Not run |
| PERF-T07 | low-light cost | Not run |
| PERF-T08 | frame age and action latency separately | Partial (W03 monotonic frame_age 7.84 ms mean / 15.85 ms p95 recorded; W16 action latency pending) |
| RES-T01 | network disabled runtime | Not run |
| RES-T02 | local model missing safe | Not run |
| RES-T03 | config atomic replacement | Not run |
| RES-T04 | corrupt config safe | Not run |
| RES-T05 | opt-in recording only | Not run |
| RES-T06 | no titles/images default | Not run |
| RES-T07 | same ablation sessions | Not run |
| RES-T08 | clean Windows packaging | Not run |
| RES-T09 | shutdown under load | Partial (W03 ThreadedCamera clean shutdown under load passed; W16 full app pending) |

## Verification procedure
For each case record fixture/preconditions, action, expected and actual result, command, environment and evidence path. Boundary timing uses injected monotonic clock, not sleeps. Camera benchmarks warm up, count distinct processed frames over elapsed wall time and report dropped frames, frame age, mean/p95/p99 and hardware. Compare retrieval against <0.2 ms and source phase-one smoke <0.5 ms separately; decide percentile before testing. Sustained ≥30 FPS target requires a camera capable of 30 FPS. Record limitations rather than lowering threshold. Source filter targets >75% RMSE reduction, <25 ms ramp lag require predeclared signal, sampling and lag estimator. Physical geometry target ±3% requires controlled pose, distance, coordinate convention and repeat trials. Classifier target ≥95% requires held-out sessions, class counts and separate NONE metrics. No clinical claims.

## Release gates
All applicable critical safety and functional tests pass; no unresolved severe safety defect; offline runtime verified; actual target hardware measurements meet approved targets or scope is explicitly revised; supervised stop and focus tests pass. Capstone additionally requires reproducible ablation and clean machine package test. Report skipped/blocked cases separately. Coverage is diagnostic, not substitute for invariants. Proposed CI: lint, syntax/type checks, unit tests on each PR, Windows integration when hardware available, no live injection in automation. Defects: S1 unintended input/privacy breach, S2 core failure, S3 degraded workflow, S4 cosmetic. S1/S2 block release.
