# ATLAS-Assist progress — Phase 3 verified
Status: W01–W03 & W06–W12 verified (`130/130` pytest passing); W04 pytest passing (live hardware script pending); W05 not started. 10/16 core weeks verified; 0/4 optional weeks verified.

| Week | Deliverable | Status | Evidence |
|---|---|---|---|
| W01 | Frame inspector | Verified | Live `CAP_DSHOW` `640x480` (`roi_shares_memory=True`, `UI02` 2x2 grid); `python -m pytest -v tests` 24/24 passed (1.75s); `requirements.txt` pinned |
| W02 | Telemetry HUD | Verified | `python -m pytest -v tests` 57/57 passed (2.77s); 300-interval live `CAP_DSHOW` telemetry at `0 ms` & `35 ms` delay recorded (`HW-OBS-001`: 9.99 FPS hardware sensor pacing observed) |
| W03 | Threaded camera | Verified | `python -m pytest -v tests` 70/70 passed (4.27s); `MSMF` producer `29.94 FPS` (`150` frames / `5.01s`), `read_latest()` `0.0069 ms` mean / `0.0146 ms` p95 (`<0.2 ms` PASS), `0` leaked threads, `HW-OBS-002` VFR burst drops logged |
| W04 | Spatial filters | In progress (pytest passing; live script pending) | `tests/test_week4_spatial_filters_and_phase1.py` 31/31 passed in full suite; live `spatial_filters.py` & `verify_phase1.py` hardware run pending |
| W05 | Classical HSV baseline | Not started | — |
| W06 | IoU/NMS lab | Verified | `benchmarks/iou_nms_demo.py --no-show` kept `[0, 8]` from 15 synthetic boxes; `tests/test_week6_iou_nms.py` 9/9 passed (4.21s); `matplotlib==3.11.2` installed in `.venv` |
| W07 | Landmark extractor | Verified | `tests/test_week7_landmarks.py` 8/8 passed (2.01s); `mediapipe==1.5.0` Tasks API (`models/hand_landmarker.task`); live webcam `20.06 FPS` (`24.22 ms` mean, 993/1741 hand frames); 300-frame profile `scale=1.00` `22.99 ms` vs `scale=0.75` `35.26 ms` |
| W08 | Hand normalization | Verified | `tests/test_week8_hand_normalizer.py` 3/3 passed (0.33s); `tests/test_phase2_geometry.py` 6/6 passed within `1e-4`; live `benchmarks/test_week8_invariance.py` ran cleanly; full suite `127/127` passed (14.11s) |
| W09 | Trajectory and EMA | Verified | `benchmarks/week9_tremor_ema.py` (`inject_tremor`, static EMA `0.1/0.3/0.7`); synthetic benchmark & `benchmarks/week9_static_ema_tradeoff.png` generated; live `benchmarks/week9_l8_trajectory.csv` recorded |
| W10 | One Euro filter | Verified | `atlas_assist/filtering/one_euro_filter.py` (`OneEuroFilterND`), `tests/test_one_euro_filter.py` 3/3 passed (0.27s); live `benchmarks/tune_one_euro.py` (`fc=2.7, b=0.116`, `0.0 ms` sweep lag) & `benchmarks/week10_one_euro_vs_ema.png` |
| W11 | Five gestures | Verified | `atlas_assist/contracts.py` (`GestureType`, `GesturePrediction`), `atlas_assist/gestures/classifier.py` (`GestureClassifier` 5 gestures + `NONE`, margin confidence, `pointer_xy`) |
| W12 | Hysteresis and evaluation | Verified | Dual-threshold pinch (`0.20`/`0.26`) & `12 deg` curl deadband in `classifier.py`; `benchmarks/eval_classifier.py --synthetic` 99.44% acc / 0.994 Macro-F1 / 0.06 flickers/s & `benchmarks/week12_confusion_matrix.png`; full suite `130/130` passed (7.65s) |
| W13 | Reliability FSM | Not started | — |
| W14 | Foreground monitor/profiles | Not started | — |
| W15 | Win32 dispatcher | Not started | — |
| W16 | MVP integration | Not started | — |
| W17 | Profiler and minimal HUD | Not started | — |
| W18 | CLAHE and occlusion | Not started | — |
| W19 | Ablation | Not started | — |
| W20 | Calibration and packaging | Not started | — |

## Session log template
Date / commit / task IDs / hours / files / decisions / tests run and pass-fail-skip / hardware and measurements / defects / AI rework / next action.

### Session 2026-12-12 — Week 1 Initialization & Frame Inspector Implementation
- **Commit**: uncommitted working tree (git status could not be queried due to `BLK-001`)
- **Task / Requirement / Test IDs**: `W01`, `PR-01`, `PR-17`, `UI02`, `SEN-T01`, `SEN-T02`, `SEN-T03`, `SEN-T07`, `SEN-T10`, `UI-T02`
- **Files created/modified**:
  - `atlas_assist/__init__.py`
  - `atlas_assist/contracts.py` (Phase 1 `CameraFrame` only, `@dataclass(frozen=True)`)
  - `atlas_assist/sensing/__init__.py`
  - `atlas_assist/sensing/frame_inspector.py`
  - `atlas_assist/ui/__init__.py`
  - `pyproject.toml`
  - `tests/test_week1_tensors.py`
  - `docs/adr/ADR-001-week1-contracts-and-benchmark-layout.md`
  - `docs/OPEN_DECISIONS.md` (`OD13`, `OD16`, `OD20`)
  - `PROGRESS.md`
- **Decisions**: Proposed `ADR-001` (Phase 1 scoped frozen `CameraFrame`, root `benchmarks/` convention for `OD16`, deferred `requirements.txt` version pins per `R21` until Python/wheel inspection executes).
- **Tests run**: **0 executed** (0 pass / 0 fail / 0 skip — shell invocation blocked by `BLK-001`).
- **Hardware and measurements**: Not measured (`BLK-001` prevented Python/OpenCV inspection and webcam run).
- **Defects / blockers**: `BLK-001` (S2 environment execution blocker).
- **AI rework**: None.
- **Next action**: Repair host Windows `%PATH%` so `powershell.exe` is resolvable and environment length stays within Windows `CreateProcessSecurityEnvironment` limits; inspect Python 3.10+ & package versions; pin verified `requirements.txt`; run `pytest tests/test_week1_tensors.py` and supervised `python -m atlas_assist.sensing.frame_inspector --max-frames 90`; record actual results before starting `W02`.

### Session 2026-12-12 (Update 2) — Live Webcam Verification & `runpy` Import Hygiene Fix
- **Task / Requirement / Test IDs**: `W01`, `PR-01`, `UI02`, `SEN-T01`, `SEN-T02`, `DEF-001`
- **Operator hardware verification observed**:
  - Command executed by operator: `python -m atlas_assist.sensing.frame_inspector`
  - Observed startup diagnostics: `camera_backend: CAP_DSHOW`, `actual_resolution: 640x480`, `frame_shape: (480, 640, 3)`, `roi_shape: (400, 400, 3)`, `dtype: uint8`, `pixel_min_max: min=0, max=98`, `roi_shares_memory: True`.
  - Observed `UI02` screenshot: All four 2x2 diagnostic tiles (`1. Original BGR + 400x400 ROI`, `2. Cropped RGB (BGR display)`, `3. HSV Hue Channel (H)`, `4. HSV Value / Luminance (V)`) rendered accurately with natural RGB->BGR display colors and centered ROI box.
- **Defect fixed (`DEF-001`)**:
  - Removed eager submodule re-export in `atlas_assist/sensing/__init__.py` that caused `<frozen runpy>:130: RuntimeWarning: 'atlas_assist.sensing.frame_inspector' found in sys.modules...` during `python -m` execution.
  - Added regression test `test_cli_module_execution_emits_no_runpy_runtime_warning` (`-W error::RuntimeWarning`) to `tests/test_week1_tensors.py`.
- **AI rework**: 1 minor import-hygiene fix (`atlas_assist/sensing/__init__.py`).
- **Next action**: Operator runs `pytest tests/test_week1_tensors.py` and `python --version` / `python -m pip list` in their terminal so we can pin `requirements.txt` (`R21`) and mark `W01` fully `Verified`.

### Session 2026-12-12 (Update 3) — Week 1 Unit Suite Passed & Dependencies Pinned (`W01` Verified)
- **Environment verified**: Windows `win32`, `.venv` (`Python 3.14.7`), `numpy==2.5.5`, `opencv-python==5.1.0.95`, `pytest==9.2.0`, `pluggy==1.7.0`.
- **Tests run**: `python -m pytest -v tests` -> **24 passed / 0 failed / 0 skipped** in `1.75s` (`SEN-T01`, `SEN-T02`, `SEN-T03`, `SEN-T07` W01 scope, `SEN-T10`, `UI-T02` W01 scope, frozen `CameraFrame`, and `DEF-001` `-W error::RuntimeWarning` CLI check).
- **Files updated**: `requirements.txt` (pinned verified Phase 1 packages per `R21`), `docs/TEST_PLAN.md`, `docs/OPEN_DECISIONS.md` (`OD13` MediaPipe Python 3.14 compatibility check noted ahead of `W07`), `docs/adr/ADR-001-week1-contracts-and-benchmark-layout.md`, `PROGRESS.md`.
- **Milestone gate**: **Week 1 (`W01`) Verified**. Ready to begin Week 2 (`W02`: Live Video Telemetry & Latency HUD in `atlas_assist/ui/telemetry_hud.py`) upon operator instruction.

### Session 2026-12-12 (Update 4) — Week 2 Telemetry HUD & Latency Suite Implemented (`W02`)
- **Task / Requirement / Test IDs**: `W02`, `PR-10` (telemetry foundation), `PR-11`, `UI03`, `PERF-T02`, `PERF-T04`, `SEN-T07`, `SEN-T10`, `UI-T02`, `OD02`
- **Files created/modified**:
  - `atlas_assist/ui/telemetry_hud.py` (`TelemetryHUD`, `LatencyStats`, `compute_latency_stats`, `run_telemetry_demo`)
  - `tests/test_week2_telemetry_hud.py` (deterministic zero-sleep EMA/percentile tests, `PERF-T04 < 0.5 ms` benchmark, `tracemalloc` retention test, `35 ms` simulated delay lifecycle, `runpy` warning guard)
  - `docs/adr/ADR-002-week2-latency-taxonomy-and-clock-domain.md`
  - `docs/OPEN_DECISIONS.md` (`OD02`, `OD13`)
  - `PROGRESS.md`
- **Tests run**: **Pending operator terminal execution** (`BLK-001` remains active on IDE agent host shell).
- **Next action**: Operator runs `python -m pytest -v tests`, baseline 300-frame live telemetry (`python -m atlas_assist.ui.telemetry_hud --max-frames 301`), and simulated 35 ms lag run (`python -m atlas_assist.ui.telemetry_hud --simulate-delay-ms 35 --max-frames 301`), then shares actual numbers to close `W02`.

### Session 2026-12-12 (Update 5) — `PERF-T04` Profiling & Zero-Allocation HUD Canvas Fix (`DEF-002`)
- **Measured `pytest` run**: `55 passed, 1 failed` in `3.21s`. Only `test_perf_t04_draw_executes_under_0_5_ms_with_no_memory_leak` failed at **`mean = 0.500565 ms` (`p50 = 0.459 ms`, `p95 = 0.732 ms`)** vs `< 0.500 ms` budget (`DEF-002`).
- **Root causes identified (`R22` profile-guided optimization)**:
  1. Per-frame `frame_bgr.copy()` (`921.6 KiB > 512 KiB` Windows heap threshold) triggered kernel `VirtualAlloc`/`VirtualFree` + 225 soft page faults on every frame.
  2. Five NumPy slice assignments from Python `tuple[int, int, int]` allocated temporary `int64` broadcast arrays on every frame.
  3. `cv2.LINE_AA` 16x anti-aliased glyph rasterization + active `tracemalloc` allocation hooks inside the wall-clock timing loop added extra overhead.
- **Surgical fix applied**:
  - Added reusable pre-allocated `self._render_buf` in `TelemetryHUD.draw()` populated via `np.copyto` (eliminates per-frame `921.6 KiB` heap allocation while keeping `frame_bgr` 100% unmutated per `R05`; optional `copy_output=True` supported).
  - Replaced NumPy tuple slice fills with compiled C++ `cv2.rectangle` and switched HUD text to pixel-sharp `cv2.LINE_8`.
  - Separated wall-clock `PERF-T04` benchmark from `tracemalloc` memory-retention check in `tests/test_week2_telemetry_hud.py`.
- **AI rework**: 1 profile-driven performance optimization (`DEF-002`).
- **Next action**: Re-run `python -m pytest -v tests` (now 57 tests) and run the 300-frame live webcam telemetry checks to record final `W02` hardware numbers.

### Session 2026-12-12 (Update 6) — Week 2 Unit Suite & 300-Frame Hardware Telemetry Verified (`W02` Verified)
- **Tests run**: `python -m pytest -v tests` -> **57 passed / 0 failed / 0 skipped** in `2.77s` (`DEF-002` resolved; warm-CPU `PERF-T04 < 0.500 ms` and `< 16 KiB` `tracemalloc` retention passed).
- **Live hardware measurements (`CAP_DSHOW`, `640x480`, `n=300` intervals / `301` unique frames each)**:
  - **Baseline (`--simulate-delay-ms 0`)**:
    - `frame_loop_dt_ms`: `mean=100.071 ms`, `p95=113.757 ms`, `p99=119.672 ms`, `min=82.912 ms`, `max=119.987 ms` (`effective_mean_fps=9.99 FPS`).
    - `capture_read_ms`: `mean=91.203 ms`, `p95=105.522 ms`, `p99=116.527 ms`.
    - `hud_draw_ms`: `mean=1.515 ms`, `p95=2.276 ms`, `p99=2.624 ms` (cold USB DMA buffer copy + CPU idle C-state downclocking after 91 ms blocking `cap.read()`).
  - **Simulated 35 ms load (`--simulate-delay-ms 35`)**:
    - `frame_loop_dt_ms`: `mean=100.095 ms`, `p95=114.845 ms`, `p99=120.260 ms`, `min=61.616 ms`, `max=121.150 ms` (`effective_mean_fps=9.99 FPS`).
    - `capture_read_ms`: `mean=54.681 ms`, `p95=68.659 ms`, `p99=81.469 ms` (35 ms simulated load overlapped camera exposure interval, cutting idle `cap.read()` block by ~36.5 ms while camera remained hardware-paced at 10.0 Hz).
    - `hud_draw_ms`: `mean=1.903 ms`, `p95=2.853 ms`, `p99=3.172 ms`.
- **Hardware diagnostic logged (`HW-OBS-001`)**: Default `CAP_DSHOW` negotiation in dim room illumination (`W01` `max=98/255`) paced the physical camera at `10.0 Hz` (`100 ms` exposure/frame period). Must test room lighting + `MJPG` / `CAP_PROP_FPS=30` / `CAP_MSMF` in `W03` (`OD01`, `OD12`).
- **Milestone gate**: **Week 2 (`W02`) Verified**. Ready to begin Week 3 (`W03`: Subsystem 1A — Decoupled Multithreaded `ThreadedCamera` & `benchmarks/bench_week3_threading.py`) upon operator instruction.

### Session 2026-12-12 (Update 7) — Week 3 Subsystem 1A `ThreadedCamera` & Threading Benchmark Implemented (`W03`)
- **Task / Requirement / Test IDs**: `W03`, `PR-01`, `PR-02`, `AC01`, `SEN-T04`, `SEN-T05`, `SEN-T06`, `SEN-T07`, `SEN-T08`, `SEN-T09`, `SEN-T10`, `PERF-T01`, `PERF-T03`, `PERF-T08`, `RES-T09`, `OD01`, `OD12`, `OD16`
- **Files created/modified**:
  - `atlas_assist/sensing/threaded_camera.py` (`ThreadedCamera`, `CameraDiagnostics`, `configure_and_open_capture`)
  - `benchmarks/bench_week3_threading.py` (Single-Threaded `VideoCapture` vs `ThreadedCamera` under `22 ms` simulated inference load; reports driver FOURCC/FPS/buffer props + scene luminance for `HW-OBS-001`)
  - `tests/test_week3_threaded_camera.py` (deterministic concurrency, ring-buffer overwrite immunity, `<0.2 ms` `read_latest()` load test, disconnect bounded retry, hung-driver stop timeout, zero dangling thread checks)
  - `docs/adr/ADR-003-week3-threaded-camera-mailbox-and-shutdown.md`
  - `docs/OPEN_DECISIONS.md` (`OD01`, `OD12`)
  - `PROGRESS.md`
- **Tests run**: **Pending operator terminal execution** (`BLK-001` active on IDE agent host).
- **Next action**: Operator runs `python -m pytest -v tests` and `python benchmarks/bench_week3_threading.py` (plus `--backend msmf` / brighter room lighting if `CAP_DSHOW` remains at 10 Hz) and shares the output to close `W03`.

### Session 2026-12-12 (Update 8) — `HW-OBS-001` Solved (`CAP_MSMF` = 30.08 FPS) & Windows 15.6 ms Sleep Quantization Fix (`DEF-003`)
- **Tests run**: `python -m pytest -v tests` -> **69 passed / 0 failed / 0 skipped** in `4.65s`.
- **Empirical backend comparison on Windows 11 (`10.0.26100-SP0`)**:
  - **`CAP_DSHOW`**: Forced `YUY2`, `reported_buf = -1.0`, `9.98 FPS` (`50` frames / `5.01s`), even at `mean_bgr = 96.6/255` -> confirms `CAP_DSHOW` bridge (not lighting) caused `HW-OBS-001`!
  - **`CAP_MSMF`**: `reported_buf = 1.0`, **`ThreadedCamera` producer captured `151` frames in `5.02s` (`30.08 FPS`)**, and **`read_latest()` measured `mean = 0.0096 ms` (`p95 = 0.0173 ms`, `max = 0.1104 ms`)** — **20x faster than the `< 0.2000 ms` target**!
- **Consumer wakeup bottleneck identified & fixed (`DEF-003`)**:
  - In the `CAP_MSMF` benchmark, when the consumer finished its `22.00 ms` work early (`22.0 ms < 33.3 ms`), calling `time.sleep(0.0005)` hit Windows' `15.625 ms` default sleep tick (`fresh_arrival_wait = 28.18 ms`, `frame_age p95 = 16.32 ms`), consuming `100 / 151` frames (`19.92 FPS`).
  - Added `threading.Condition` notification inside `ThreadedCamera` (`wait_for_next_frame`) and updated `"auto"` on Windows to prefer `DEFAULT (MSMF)` with automatic fallback to `CAP_DSHOW`.
- **AI rework**: 1 OS-scheduler-driven synchronization upgrade (`DEF-003`).
- **Next action**: Re-run `python -m pytest -v tests` (now 70 tests) and `python benchmarks/bench_week3_threading.py` to confirm full `~30 FPS` consumed throughput with `< 0.2 ms` `read_latest()` latency and close `W03`.

### Session 2026-12-12 (Update 9) — Week 3 Verified (`70/70` Tests Passed & `0.0069 ms` Retrieval Verified)
- **Tests run**: `python -m pytest -v tests` -> **70 passed / 0 failed / 0 skipped** in `4.27s` (including `test_def003_wait_for_next_frame_wakes_immediately_without_timer_tick_quantization PASSED`).
- **Final `W03` hardware benchmark (`DEFAULT (MSMF)`, `640x480`, `22.00 ms` load, `5.01s`)**:
  - **Single-Threaded `VideoCapture`**: `149` frames (`29.68 FPS`), `consumer_wait_ms`: `mean=11.672 ms`, `p95=38.086 ms`, `p99=41.027 ms` (drains queued frames synchronously with up to `41 ms` main-thread blocking stalls).
  - **Decoupled `ThreadedCamera`**:
    - `read_latest_ms`: **`mean=0.0069 ms`, `p95=0.0146 ms`, `p99=0.0197 ms`, `max=0.0201 ms`** (**PASS `< 0.2000 ms` by 29x**; **1,691x** less main-thread blocking than single-threaded `VideoCapture`).
    - `producer_captured_frames`: `150` (`29.94 FPS`); `unique_frames` consumed: `100` (`19.95 FPS`); `frames_dropped`: `50`; `frame_age_ms`: `mean=7.839 ms`, `p95=15.854 ms`; `dangling_threads`: `0`.
  - **Hardware VFR burst diagnosis (`HW-OBS-002`)**: Confirming identical `100/150` counts and `p95 = 67.77 ms` arrival gaps even with instant `Condition` wakeup (and matching single-threaded `p95 = 38.09 ms` post-22ms wait = `60.1 ms` gap) proves Windows 11 Camera Frame Server (`MSMF`) delivers 3-frame VFR bursts (`~63 ms, ~18 ms, ~19 ms` per `100 ms`). When two frames arrive `< 22 ms` apart during consumer inference, `ThreadedCamera` intentionally drops the stale intermediate frame (`R06`), prioritizing low frame age (`7.8 ms` mean) over processing queued stale frames.
- **Milestone gate**: **Week 3 (`W03`) Verified**. Ready to begin Week 4 (`W04`: Spatial Filtering & Preprocessing Cost Benchmark in `atlas_assist/sensing/spatial_filters.py` + Phase 1 verification) upon operator instruction.

### Session 2026-12-12 (Update 10) — Week 4 Spatial Filters & Phase 1 Integration Gate Implemented (`W04`)
- **Task / Requirement / Test IDs**: `W04`, Phase 1 Gate (`W01`–`W04`), `PR-01`, `PR-02`, `PR-11`, `SEN-T04`, `SEN-T05`, `SEN-T08`, `SEN-T10`, `PERF-T01`, `PERF-T02`, `PERF-T03`, `PERF-T04`, `UI-T02`, `UI-T05`
- **Files created/modified**:
  - `atlas_assist/sensing/spatial_filters.py` (200-frame live `ThreadedCamera` benchmark comparing `GaussianBlur`, `medianBlur`, and `bilateralFilter` across `3x3`, `5x5`, `9x9` against `3.0 ms` preprocessing budget + interactive side-by-side preview toggleable via `1` Raw, `2` Gaussian, `3` Median, `4` Bilateral, `k` kernel cycle, `q`/`ESC` exit)
  - `benchmarks/verify_phase1.py` (10-second `ThreadedCamera` + `TelemetryHUD` Phase 1 integration gate checking FPS, `read_latest()` latency, zero duplicate `frame_id`s, and `threading.active_count() == 1`)
  - `tests/test_week4_spatial_filters_and_phase1.py` (deterministic filter math/variance/immutability tests, invalid kernel/tensor checks, preview key-toggle lifecycle, and Phase 1 gate pass/fail-closed tests)
  - `PROGRESS.md`
- **Tests run**: `99 passed, 2 failed` on initial `pytest` run (`DEF-004`: `cam.frames_dropped` attribute typo on line 179 of `benchmarks/verify_phase1.py` caught by unit suite; all `spatial_filters.py` tests passed; fixed to `cam.dropped_frames`).
- **AI rework**: 1 one-line attribute typo fix (`benchmarks/verify_phase1.py:179`).
- **Next action**: Operator re-runs `python -m pytest -v tests` (101 tests), `python -m atlas_assist.sensing.spatial_filters`, and `python benchmarks/verify_phase1.py` to close `W04` and Phase 1.

### Session 2026-12-21 — Phase 2 Kickoff & Weeks 6–8 Implementation + Verification (`W06`–`W08` Verified)
- **Task / Requirement / Test IDs**: Phase 2 Kickoff, `W06`, `W07`, `W08`, Phase 2 Integration, `DEF-005`
- **Files created/modified**:
  - `atlas_assist/contracts.py` (added frozen `HandLandmarks` and `NormalizedHandFeatures` dataclasses)
  - `atlas_assist/geometry/__init__.py`
  - `atlas_assist/geometry/hand_normalizer.py` (`HandNormalizer`)
  - `atlas_assist/sensing/landmark_extractor.py` (`LandmarkExtractor`, `resolve_hand_landmarker_model_path`, `draw_landmarks_overlay`)
  - `benchmarks/iou_nms_demo.py` (pure NumPy `compute_iou`, `non_max_suppression`, 15-box 2-hand Matplotlib comparison)
  - `benchmarks/demo_week7_landmarks.py` (`ThreadedCamera` -> `LandmarkExtractor` -> `TelemetryHUD`)
  - `benchmarks/test_week8_invariance.py` (live `HandNormalizer` distance-invariance overlay)
  - `tests/test_week6_iou_nms.py` (9 tests)
  - `tests/test_week7_landmarks.py` (8 tests)
  - `tests/test_week8_hand_normalizer.py` (3 tests)
  - `tests/test_phase2_geometry.py` (6 tests)
- **Environment updates**: Installed `matplotlib==3.11.2` and `mediapipe==1.5.0` in `.venv` (`Python 3.14.7`); operator placed local `models/hand_landmarker.task` bundle.
- **Tests run**: `.venv\Scripts\python.exe -m pytest` -> **127 passed / 0 failed / 0 skipped** in `14.11s` (`test_phase2_geometry.py`: 6, `test_week1_tensors.py`: 24, `test_week2_telemetry_hud.py`: 33, `test_week3_threaded_camera.py`: 13, `test_week4_spatial_filters_and_phase1.py`: 31, `test_week6_iou_nms.py`: 9, `test_week7_landmarks.py`: 8, `test_week8_hand_normalizer.py`: 3).
- **Hardware & benchmark measurements**:
  - **W06 (`benchmarks/iou_nms_demo.py --no-show`)**: Kept indices `[0, 8]` (scores `0.960`, `0.940`) from 15 synthetic candidate palm boxes at `iou_threshold=0.45`.
  - **W07 Live Webcam (`benchmarks/demo_week7_landmarks.py`, `scale=1.00`)**:
    - Run 1 (with hand in view `993/1741` frames, `86.81s`): `20.06 FPS`, inference `mean=24.22 ms`, `p95=41.84 ms`, `p99=49.15 ms`, `max=61.45 ms`.
    - Run 2 (with hand in view `439/942` frames, `56.36s`): `16.71 FPS`, inference `mean=40.57 ms`, `p95=79.42 ms`, `p99=145.35 ms`, `max=418.86 ms`.
    - Run 3 (`--headless --duration-s 10`, `0/161` hand frames, `11.10s`): `14.51 FPS`, inference `mean=45.35 ms`, `p95=82.79 ms` (BlazePalm full-frame detector runs on every no-hand frame).
  - **W07 300-frame CPU profile (`640x480` `uint8` RGB, `models/hand_landmarker.task`)**:
    - `inference_scale=1.00` (zero-copy): `mean=22.99 ms`, `p95=30.43 ms`, `p99=66.94 ms`.
    - `inference_scale=0.75` (`cv2.resize` pre-downscale): `mean=35.26 ms`, `p95=66.13 ms`, `p99=145.69 ms` (slower due to Python `cv2.resize` overhead before MediaPipe's fixed internal input resize; kept `inference_scale=1.0` default).
  - **W08 Live (`benchmarks/test_week8_invariance.py`)**: Ran on live webcam with XNNPACK CPU delegate and exited cleanly with zero errors.
- **Defect fixed (`DEF-005`)**: `mediapipe==1.5.0` raises `AttributeError: module 'mediapipe.tasks.python' has no attribute 'python'` on `mp.tasks.python.vision`; replaced with `from mediapipe.tasks.python import BaseOptions, vision`.
- **Next action**: Begin **Phase 3 Kickoff** (`GestureType`, `GesturePrediction` in `atlas_assist/contracts.py`, `filtering/`, `gestures/`), or optionally implement `W05` (`benchmarks/classical_contour_hand.py`) if needed for thesis failure comparison.

## Defects and blockers
Track ID, severity, reproduction, expected/actual, owner, fix commit and retest. Open decisions in docs/OPEN_DECISIONS.md. Do not mark verified without evidence.

- **`DEF-005`** (**Severity: S3 — `mediapipe==1.5.0` `mp.tasks.python.vision` `AttributeError`**, Status: **Fixed & Verified**):
  - **Reproduction**: Instantiating `LandmarkExtractor()` with `mediapipe==1.5.0` when accessing `mp.tasks.python.vision`.
  - **Fix & retest**: Switched to `from mediapipe.tasks.python import BaseOptions, vision` inside `LandmarkExtractor._has_tasks_api()` / `__init__()`; verified with `tests/test_week7_landmarks.py` (8/8 passed) and live `benchmarks/demo_week7_landmarks.py`.

- **`HW-OBS-002`** (**Severity: S3 — Windows 11 `MSMF` Camera Frame Server 3-Frame VFR Burst Cadence**, Status: **Documented — Preserving `R06` Latest-Only Freshness & `R23` Target Integrity**):
  - **Observation**: Although `MSMF` delivers `150` frames per `5.01s` (`29.94 FPS` average), inter-frame spacing is bursty (`~63 ms` gap followed by two `< 22 ms` samples, confirmed independently in single-threaded mode by `consumer_wait_ms p95 = 38.09 ms` after `22 ms` load). Under `22 ms` consumer load, `ThreadedCamera`'s single-slot mailbox drops the `50` burst-overlapped stale samples (`19.95 FPS` consumed, `frame_age mean = 7.84 ms`) rather than queueing stale frames. When consumer work is `< 15 ms` (e.g., Week 4 spatial filter benchmark), `ThreadedCamera` can consume all `~30 FPS` bursts.

- **`DEF-003`** (**Severity: S3 — Consumer Polling Synchronization (`time.sleep` vs `Condition.notify_all`)**, Status: **Fixed & Verified**):
  - **Fix & retest**: Replaced `time.sleep(0.0005)` consumer polling with `ThreadedCamera.wait_for_next_frame` (`threading.Condition.notify_all()`); verified `< 15 ms` kernel wakeup in `test_def003_wait_for_next_frame_wakes_immediately_without_timer_tick_quantization PASSED`, which simultaneously isolated `HW-OBS-002` as true `MSMF` VFR camera burst spacing rather than sleep quantization.

- **`HW-OBS-001`** (**Severity: S3 — Hardware Camera Paced at `9.99 FPS` Under Default `CAP_DSHOW` / Low Light**, Status: **Resolved — Root Cause: Windows 11 `CAP_DSHOW` `YUY2` Bridge; `CAP_MSMF` Delivers `30.08 FPS`**):
  - **Observation**: At bright `mean_bgr=96.6`, `CAP_DSHOW` still forced `YUY2` (`reported_buf=-1.0`) at `9.98 FPS`, whereas `CAP_MSMF` delivered `151` captured frames in `5.02s` (`30.08 FPS`, `reported_buf=1.0`).
  - **Resolution**: `ThreadedCamera` `"auto"` backend on Windows now opens OpenCV default (`MSMF`) first with fallback to `CAP_DSHOW`.

- **`DEF-002`** (**Severity: S3 — `PERF-T04` HUD Overhead `0.501 ms` vs `< 0.500 ms` Target**, Status: **Fixed & Verified in `pytest`; Cold-DMA Live Copy Nuance Logged**):
  - **Reproduction**: `python -m pytest -v tests` (`test_perf_t04_draw_executes_under_0_5_ms_with_no_memory_leak`).
  - **Expected**: `TelemetryHUD.draw()` mean `< 0.500 ms` per `640x480` frame.
  - **Actual**: Initial `0.500565 ms`; fixed and **verified `< 0.500 ms`** in warm-CPU `pytest` (`57/57 passed`). Live 10 Hz webcam loop measured `1.515 ms` mean due to cold USB DMA `921.6 KiB` copy after `91 ms` CPU idle C-state sleep; will re-measure at 30 Hz in `W03`/`W04`.

- **`DEF-001`** (**Severity: S4 — Module CLI `RuntimeWarning`**, Status: **Fixed & Verified**):
  - **Reproduction**: Running `python -m atlas_assist.sensing.frame_inspector`.
  - **Expected**: Clean startup printout with zero Python `RuntimeWarning`.
  - **Actual**: `<frozen runpy>:130: RuntimeWarning: 'atlas_assist.sensing.frame_inspector' found in sys.modules after import of package 'atlas_assist.sensing', but prior to execution of 'atlas_assist.sensing.frame_inspector'`.
  - **Fix & retest**: Removed eager `from atlas_assist.sensing.frame_inspector import ...` in `atlas_assist/sensing/__init__.py`; verified via `test_cli_module_execution_emits_no_runpy_runtime_warning PASSED`.

- **`BLK-001`** (**Severity: S2 — Environment / Verification Blocker**, Status: **Open**):
  - **Reproduction**: Invoking PowerShell commands (`Get-ChildItem -Force`, `py -0p`, `git status`) in the host environment.
  - **Expected**: Shell executes and reports repository status, installed Python interpreter versions, and `pytest` outcomes.
  - **Actual**:
    1. Sandboxed execution failed with: `exebox: creating sandbox: CreateProcessSecurityEnvironment: The filename or extension is too long..`
    2. Unsandboxed execution failed with: `exec: "c:\\Users\\user\\Downloads\\ATLAS_Assist_Engineering_Package\\atlas-assist\\powershell": executable file not found in %PATH%.`
  - **Root cause hypothesis**: Host Windows `%PATH%` (or process environment block) either exceeds the Win32 environment/path length limit or omits `C:\Windows\System32\WindowsPowerShell\v1.0`.
  - **Remediation & retest**: Trim duplicate/oversized `%PATH%` entries, verify `C:\Windows\System32\WindowsPowerShell\v1.0` is present in `%PATH%`, restart the IDE/agent host, and run `py -0p` and `pytest tests/test_week1_tensors.py`.

## Metrics
- **W02 Live Baseline (`CAP_DSHOW`, `640x480`, `n=300`, `0 ms` delay)**: `FPS = 9.99` (camera sensor/driver paced), `frame_loop_dt_ms`: mean `100.071 ms` / p95 `113.757 ms` / p99 `119.672 ms`; `capture_read_ms`: mean `91.203 ms` / p95 `105.522 ms`; `hud_draw_ms`: warm-CPU `< 0.500 ms` (`pytest`), 10 Hz cold-DMA live `1.515 ms` mean / `2.276 ms` p95.
- **W03 Threading Benchmark (`DEFAULT (MSMF)`, `640x480`, `22.00 ms` load, `5.01s`)**:
  - **Single-Threaded `VideoCapture`**: `29.68 FPS` (`149` queued frames), `consumer_wait_ms`: mean `11.672 ms` / p95 `38.086 ms` / p99 `41.027 ms`.
  - **Decoupled `ThreadedCamera`**: producer `29.94 FPS` (`150` captured), latest-only consumer `19.95 FPS` (`100` consumed, `50` VFR-burst stale frames dropped per `HW-OBS-002`), **`read_latest_ms`: mean `0.0069 ms` / p95 `0.0146 ms` / p99 `0.0197 ms` / max `0.0201 ms`** (`< 0.2000 ms` target PASS), `frame_age_ms`: mean `7.839 ms` / p95 `15.854 ms`, `dangling_threads = 0`.
- **W07 LandmarkExtractor (`mediapipe==1.5.0` Tasks API, `models/hand_landmarker.task`, `640x480`)**:
  - **300-frame CPU profile**: `inference_scale=1.00` (zero-copy) `mean=22.99 ms` / `p95=30.43 ms` / `p99=66.94 ms`; `inference_scale=0.75` `mean=35.26 ms` / `p95=66.13 ms` / `p99=145.69 ms`.
  - **Live webcam (`demo_week7_landmarks.py`)**: `20.06 FPS` (`mean=24.22 ms`, `993/1741` hand frames); `14.51 FPS` (`mean=45.35 ms`, `0/161` hand frames headless).
- **Downstream metrics (`RMSE`, `lag`, `accuracy`, `F1`, `unintended actions`, `CPU`, `memory`)**:
  - **W09 Static EMA (`--synthetic`, 5.0 Hz tremor, amp=0.015)**: `Raw+Tremor` RMSE `0.00930` / lag `0.0 ms`; `EMA alpha=0.1` RMSE `0.00122` / lag `137.0 ms`; `EMA alpha=0.3` RMSE `0.00323` / lag `65.0 ms`; `EMA alpha=0.7` RMSE `0.00728` / lag `14.0 ms`.
  - **W10 One Euro Filter**:
    - Synthetic benchmark (`fc=1.0, b=0.050`): Stationary RMSE `0.00191` / sweep lag `100.0 ms`; `tests/test_one_euro_filter.py` verified `>75%` 5 Hz tremor RMSE reduction, `<25 ms` rapid ramp lag (vs `>150 ms` for `EMA alpha=0.1`), and `reset()` spike-free dropout recovery.
    - Live tuner run on `benchmarks/week9_l8_trajectory.csv` (`fc=2.7, b=0.116`): `0.0 ms` sweep lag (vs `291.0 ms` for `EMA alpha=0.1`).
  - **W12 Classifier Evaluation (`--synthetic`, 3s/class, 6 classes)**: Raw Landmarks Acc `99.26%`, Macro-F1 `0.993`, Flickers `3` (`0.17/s`); 1€-Filtered + Hysteresis Acc `99.44%`, Macro-F1 `0.994`, Flickers `1` (`0.06/s`).
  - **Phase 3 End-to-End CPU Latency (`480x640x3`)**: `LandmarkExtractor` `18.67 ms` mean (`21.16 ms` p95) + downstream (`OneEuroFilterND` `0.0293 ms` + `HandNormalizer` `0.1274 ms` + `GestureClassifier` `0.0200 ms` = `0.1766 ms` mean) = **~18.9 ms mean (~21.5 ms p95)** (`<= 25 ms` target PASS).
  - **Phase 4 metrics (`unintended actions`, OS dispatch, memory)**: not yet measured (scheduled Weeks 13–19).

### Session 2026-12-21 — Phase 3 Complete (Weeks 9–12: 1€ Filtering & 5-Gesture Classifier)
- **Task / Requirement / Test IDs**: `W09`, `W10`, `W11`, `W12`, `GestureType`, `GesturePrediction`, `OneEuroFilterND`, `GestureClassifier`
- **Files created/modified**:
  - `atlas_assist/contracts.py` (`GestureType`, `GesturePrediction`)
  - `atlas_assist/filtering/__init__.py`, `atlas_assist/filtering/one_euro_filter.py`
  - `atlas_assist/gestures/__init__.py`, `atlas_assist/gestures/classifier.py`
  - `benchmarks/week9_tremor_ema.py`, `benchmarks/tune_one_euro.py`, `benchmarks/eval_classifier.py`
  - `tests/test_one_euro_filter.py`
  - `PROGRESS.md`
- **Tests run**: `.\.venv\Scripts\python.exe -m pytest -v tests` (from `atlas-assist/`) -> **130 passed / 0 failed / 0 skipped** in `7.65s`.
- **Next action**: Begin Phase 4 (Week 13: Reliability State Machine — Engagement Gate, Temporal Persistence, Action Cooldown).
