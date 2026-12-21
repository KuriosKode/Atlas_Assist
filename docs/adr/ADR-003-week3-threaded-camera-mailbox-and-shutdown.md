# ADR-003 — Week 3 ThreadedCamera Latest-Frame Mailbox, Read-Only Buffers, and Bounded Fault/Shutdown Semantics
Status: proposed
Date and owner: 2026-12-12 / Principal CV & Systems Engineering Agent
Context and requirement IDs: PR-01, PR-02, AC01, SEN-T04..SEN-T10, PERF-T01, PERF-T03, PERF-T08, RES-T09, R05, R06, R07, R08, R12, R16, OD01, OD12, OD16

## Options considered
1. **Producer-consumer buffer sharing (`R05`, `R06`, `SEN-T09`)**:
   - Option A: Multi-frame `queue.Queue` or in-place overwrite of a shared `(480, 640, 3)` buffer under lock.
   - Option B: Single-slot latest-frame mailbox (`_latest_frame: Optional[CameraFrame]`) updated by reference swap under `threading.Lock`, with producer-side BGR detachment (`cv2.flip` or `.copy()`), BGR-to-RGB pre-conversion outside the lock, and `writeable = False` set on both `bgr` and `rgb` `ndarray`s prior to publication.
2. **Disconnect retry & native capture shutdown (`OD12`, `R12`, `SEN-T06`, `SEN-T07`, `SAD.md`)**:
   - Option A: Infinite retry loop with `time.sleep`, or calling `cap.release()` from the main thread concurrently with `cap.read()` on the worker thread.
   - Option B: Exclusive worker-thread ownership of `cap` (`cap.release()` in worker `finally:`), interruptible backoff via `_stop_event.wait(retry_delay_s)`, bounded `max_consecutive_failures = 10` latching `CAMERA_LOST` and clearing `_latest_frame = None` (so stale frames are never consumed after camera loss), and explicit `TimeoutError("STOPPED: ...")` if a hung native driver blocks past `stop_timeout_s`.
3. **30 FPS UVC stream negotiation & consumer wakeup (`HW-OBS-001`, `DEF-003`, `OD01`, `OD12`)**:
   - Option A: Prefer `CAP_DSHOW` and poll for next frames using `time.sleep(0.0005)`.
     - Measured on Windows 11 (`10.0.26100`): `CAP_DSHOW` locked to `FOURCC: YUY2`, `reported_buf = -1.0`, and `9.98 FPS`; under `CAP_MSMF`, producer captured `151` frames in `5.02s` (`30.08 FPS`) with `reported_buf = 1.0`, **but** consumer `time.sleep(0.0005)` rounded up to `15.625 ms` Windows timer ticks (`fresh_arrival_wait = 28.18 ms`, `frame_age p95 = 16.32 ms`), consuming only `100 / 151` frames (`19.92 FPS`, `DEF-003`).
   - Option B (adopted): Default `"auto"` on Windows to OpenCV default (`CAP_MSMF`, with automatic fallback to `CAP_DSHOW`), keep `read_latest()` strictly non-blocking (`0.0096 ms` mean), and notify waiting consumers directly via `threading.Condition.notify_all()` (`wait_for_next_frame`) to wake on new frames with zero `15.625 ms` timer quantization and zero CPU spin.

## Decision and rationale
Adopt **Option B** across all three dimensions in `atlas_assist/sensing/threaded_camera.py` and `benchmarks/bench_week3_threading.py`:
- Keeps critical-section hold time under `~1 µs` (pointer swap + `dropped_frames` increment), achieving `< 0.01 ms` `read_latest()` consumer latency (`< 0.2 ms` target).
- Eliminates race corruption even when OS drivers reuse internal capture ring buffers (`SEN-T09`).
- Prevents concurrent `cap.read()` / `cap.release()` undefined behavior in C++ DirectShow/MSMF backends (`SAD.md`).

## Five-philosophy alignment
- **Ousterhout**: `ThreadedCamera` hides threading, locks, FOURCC negotiation, RGB conversion, and retry/cleanup behind `start()`, `read_latest(last_seen_id)`, and `stop()`.
- **Unix**: `benchmarks/bench_week3_threading.py` reports explicit driver properties, luminance, dropped counts, and both `OD01` gates (`30 FPS / 0.2 ms` target and `28 FPS / 0.5 ms` Phase 1 smoke).
- **Systemantics**: Directly tests whether `MJPG + FPS=30` or `CAP_MSMF` / room lighting resolves `HW-OBS-001` (`9.99 FPS`).
- **SICP**: Injected `capture_factory` and `monotonic_fn` make concurrency, disconnect, and timeout tests 100% deterministic.
- **DDIA**: Bounded single-slot latest-frame mailbox with monotonic `frame_id` event identity and explicit `dropped_frames` accounting.

## Safety/privacy implications
- Latching `CAMERA_LOST` immediately clears `_latest_frame` so downstream consumers receive `None` instead of acting on stale frames (`R08`, `R12`).
- Zero raw frames persisted; zero OS input dispatch (`R11`, `R18`).

## Trade-offs and rejected alternatives
- Pre-converting `rgb` for every captured hardware frame costs ~`0.15 ms` on the background producer thread even if a frame is subsequently dropped while the consumer is busy, which is far cheaper than paying `0.15 ms` on the consumer's critical inference thread or holding a lock during `cvtColor`.

## Verification and rollback
- Verify via `python -m pytest -v tests` and live hardware runs:
  - `python benchmarks/bench_week3_threading.py`
  - Optional backend comparison for `HW-OBS-001`: `python benchmarks/bench_week3_threading.py --backend msmf`
- Rollback: revert `atlas_assist/sensing/threaded_camera.py`, `benchmarks/bench_week3_threading.py`, and `tests/test_week3_threaded_camera.py`.

## Approval and evidence
- **W03 verified evidence (2026-12-12, Windows 11 `10.0.26100-SP0`, Python `3.14.7`)**:
  - Unit & concurrency suite: `python -m pytest -v tests` -> **70 passed in 4.27s** (`0` failed, `0` skipped).
  - Live `DEFAULT (MSMF)` `640x480` benchmark under `22.00 ms` simulated inference load (`5.01s`):
    - **Producer capture rate**: `150` unique frames in `5.01s` (**`29.94 FPS`**, `reported_buf = 1.0`, `mean_bgr = 96.8/255`), vs `9.98 FPS` (`50` frames / `5.01s`, `reported_buf = -1.0`) under `CAP_DSHOW`.
    - **`read_latest()` retrieval latency (`PERF-T03`)**: **`mean = 0.0069 ms`, `p95 = 0.0146 ms`, `p99 = 0.0197 ms`, `max = 0.0201 ms`** (**29x faster** than `< 0.2000 ms` target; **1,691x faster** than single-threaded `consumer_wait_ms` `11.672 ms` mean / `38.086 ms` p95).
    - **VFR burst mailbox behavior (`HW-OBS-002`)**: Windows 11 Camera Frame Server (`MSMF`) emitted 3-frame VFR bursts (`p95` inter-frame gap `~60–67 ms` followed by pairs `< 22 ms` apart); `ThreadedCamera`'s single-slot mailbox skipped `50` burst-overlapped stale frames (`100` fresh frames consumed = `19.95 FPS`, `frame_age_ms` `mean = 7.839 ms`, `p95 = 15.854 ms`), whereas synchronous single-threaded `VideoCapture` drained all `149` queued frames (`29.68 FPS`) at the expense of `38.086 ms` `p95` blocking stalls on the main thread.
    - **Shutdown hygiene (`SEN-T08`)**: `dangling_threads = 0`.
- ADR status remains `proposed` pending human sign-off on `OD01` and `OD12`.
