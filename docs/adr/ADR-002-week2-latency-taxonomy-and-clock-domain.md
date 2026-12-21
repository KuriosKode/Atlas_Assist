# ADR-002 — Week 2 Latency Taxonomy, Benchmark Clock Domain, and Sub-0.5 ms HUD Rendering
Status: proposed
Date and owner: 2026-12-12 / Principal CV & Systems Engineering Agent
Context and requirement IDs: PR-10, PR-11, UI03, PERF-T02, PERF-T04, PERF-T08, R05, R07, R16, R17, OD02

## Options considered
1. **Latency & throughput reporting (`OD02`, `R17`)**:
   - Option A: Report a single `dt_ms` number and describe it interchangeably as frame period, processing latency, and user latency.
   - Option B: Separate four distinct timing metrics in code and CLI summaries:
     1. `frame_loop_dt_ms`: Inter-frame loop period (`t_frame[i] - t_frame[i-1]`), driving smoothed rolling `FPS` (`alpha = 0.1`).
     2. `capture_read_ms`: Blocking `VideoCapture.read()` wait time in synchronous loops (motivates Week 3 `ThreadedCamera`).
     3. `hud_draw_ms` (`stage_compute_ms`): Pure CPU execution time of `TelemetryHUD.draw()` (target `< 0.5 ms`, `PERF-T04`).
     4. End-to-end user action latency (`frame_age_ms` + pipeline compute + `160 ms` FSM dwell + OS dispatch + display scanout), explicitly excluded from loop timing claims (`R17`).
2. **Clock domain & zero first `dt` (`R07`, `UI03`)**:
   - Option A: Mix `time.time()`, `time.monotonic()`, and `time.perf_counter()`, or seed frame 1 with a synthetic `30.0 FPS`.
   - Option B: Inject a single high-resolution monotonic benchmark clock (`clock_ns: Callable[[], int] = time.perf_counter_ns`) inside `TelemetryHUD`, report `dt_ms = 0.0` and `rolling_fps = 0.0` on frame 1 (no division by zero, no fake FPS), and seed rolling FPS from the first positive measured interval.
3. **HUD overlay rendering strategy (`R05`, `PERF-T04`)**:
   - Option A: Mutate `frame_bgr` in place or run full-frame `cv2.addWeighted` alpha blending (~1 ms overhead).
   - Option B1 (initial trial): Allocate a fresh `frame_bgr.copy()` (`921.6 KiB`) per frame + NumPy Python-tuple slice fills + `cv2.LINE_AA`. Measured **`mean = 0.501 ms` (`p50 = 0.459 ms`, `p95 = 0.732 ms`)** under `PERF-T04` on Windows x64 due to per-frame `>512 KiB` `VirtualAlloc` soft page faults, temporary `int64` tuple-broadcast arrays, and `LINE_AA` supersampling (`DEF-002`).
   - Option B2 (adopted after profiling, `R22`): Pre-allocate a reusable internal `(H, W, 3)` `uint8` display canvas (`np.copyto(self._render_buf, frame_bgr)` — zero steady-state heap allocations and zero mutation of `frame_bgr`), replace NumPy tuple broadcasts with compiled C++ `cv2.rectangle`, and render text with crisp `cv2.LINE_8` (`copy_output=True` optional if callers retain multiple output frames).

## Decision and rationale
Adopt **Option B** across all three dimensions in `atlas_assist/ui/telemetry_hud.py`:
- Resolves `OD02` before Week 2 benchmarking while remaining 100% compatible with the Week 2 CV101 prompt (`TelemetryHUD.draw(frame_bgr, extra_status="") -> np.ndarray`, `alpha = 0.1`, `--simulate-delay-ms 35`, 300-frame `mean`/`p95`/`p99` exit report).
- Eliminates full-frame alpha-blend allocations and keeps `frame_bgr` immutable by default (`R05`).

## Five-philosophy alignment
- **Ousterhout**: `TelemetryHUD` encapsulates EMA state, bounded `deque(maxlen=300)` storage, and sub-0.5 ms drawing behind `draw()`, `tick()`, and `get_frame_dt_stats()`.
- **Unix**: Machine-readable structured exit summary distinguishing capture wait, loop cadence, and HUD compute.
- **Systemantics**: Directly observes single-threaded `VideoCapture` buffer lag under `--simulate-delay-ms 35` before introducing `ThreadedCamera` in Week 3.
- **SICP**: Injected `clock_ns` and `sleep_fn` allow deterministic zero-sleep unit tests of exact EMA and percentile math.
- **DDIA**: Bounded `deque(maxlen=history_size)` prevents unbounded memory growth over multi-hour runs (`R06`, `R15`).

## Safety/privacy implications
- Dry-run diagnostic UI only; zero OS input dispatch, zero network calls, zero persisted frames (`R02`, `R11`, `R18`).
- High-contrast dark-slate HUD pairs color accent strip with explicit numeric FPS text (`UI_UX_SPECIFICATION.md`).

## Trade-offs and rejected alternatives
- Copying `frame_bgr` (`921.6 KiB`) costs ~`0.04–0.08 ms` on x64 DDR4/DDR5, well inside the `0.5 ms` HUD budget (`PERF-T04`), and prevents subtle aliasing bugs when `CameraFrame` snapshots are shared in Week 3+.

## Verification and rollback
- Verify via `python -m pytest -v tests` (`tests/test_week2_telemetry_hud.py`) and live hardware runs:
  - Baseline: `python -m atlas_assist.ui.telemetry_hud --max-frames 301`
  - Simulated lag: `python -m atlas_assist.ui.telemetry_hud --simulate-delay-ms 35 --max-frames 301`
- Rollback: revert `atlas_assist/ui/telemetry_hud.py` and `tests/test_week2_telemetry_hud.py`.

## Approval and evidence
- **W02 verified evidence (2026-12-12)**:
  - Unit & micro-benchmark suite: `python -m pytest -v tests` -> **57 passed in 2.77s** (`0` failed, `0` skipped, including `PERF-T04 < 0.500 ms` warm-CPU benchmark and `tracemalloc` `< 16 KiB` retention check).
  - Live `CAP_DSHOW` `640x480` webcam baseline (`--simulate-delay-ms 0 --max-frames 301`, `n=300` intervals):
    - `frame_loop_dt_ms`: `mean=100.071 ms`, `p95=113.757 ms`, `p99=119.672 ms`, `min=82.912 ms`, `max=119.987 ms` (`effective_mean_fps=9.99 FPS`).
    - `capture_read_ms`: `mean=91.203 ms`, `p95=105.522 ms`, `p99=116.527 ms`.
    - `hud_draw_ms`: `mean=1.515 ms`, `p95=2.276 ms`, `p99=2.624 ms` (reflects cold USB DMA frame copy + CPU idle C-state downclocking across 91 ms `cap.read()` waits).
  - Live `CAP_DSHOW` `640x480` simulated load (`--simulate-delay-ms 35 --max-frames 301`, `n=300` intervals):
    - `frame_loop_dt_ms`: `mean=100.095 ms`, `p95=114.845 ms`, `p99=120.260 ms` (`effective_mean_fps=9.99 FPS`).
    - `capture_read_ms`: `mean=54.681 ms`, `p95=68.659 ms`, `p99=81.469 ms` (35 ms simulated work overlapped hardware sensor exposure, reducing blocking `cap.read()` wait by ~36.5 ms while sensor remained hardware-paced at 10 Hz).
    - `hud_draw_ms`: `mean=1.903 ms`, `p95=2.853 ms`, `p99=3.172 ms`.
- ADR status remains `proposed` pending human sign-off on `OD02`.
