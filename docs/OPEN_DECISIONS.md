# Open decisions and source tensions
| ID | Issue | Proposed resolution / gate |
|---|---|---|
| OD01 | 30 FPS/0.2 ms target vs 28 FPS/0.5 ms smoke | retain both, define percentile and reference hardware before W03 (W03 measured on Windows 11 integrated webcam: `read_latest()` `mean=0.0069 ms, p95=0.0146 ms` passes `<0.2 ms`; `MSMF` producer captures `29.94 FPS`, while VFR burst spacing drops 1/3 overlapped frames under `22 ms` load -> `19.95 FPS` latest-only consumed (`HW-OBS-002`); test external constant-30Hz UVC camera if strict 30 Hz uniform spacing required) |
| OD02 | 33.3 ms frame period vs user latency | separate throughput, compute, frame age and dwell latency before W02 (proposed taxonomy implemented in `atlas_assist/ui/telemetry_hud.py` and documented in `docs/adr/ADR-002-week2-latency-taxonomy-and-clock-domain.md`, pending human sign-off) |
| OD03 | normalized image coordinates vs metric 3D and 30–75/80 cm | approve aspect/depth convention and physical protocol before W08 |
| OD04 | filter targets not guaranteed by defaults; near-zero lag undefined | pre-register signal, RMSE and lag estimator before W09 |
| OD05 | accuracy denominator, sample size, NONE, held-out data | pre-register session split and metrics before W12 |
| OD06 | 500 ms fist toggle and held-gesture repeat ambiguity | release latch, fake-clock boundaries before W13 |
| OD07 | 8 s idle timeout vs 300 ms optional occlusion grace | immediate suppression, proposed disarm/re-engage on loss; approve before W13 |
| OD08 | default generic mappings and cursor behavior | unknown target no-op, explicit cursor gate; approve before W14 |
| OD09 | 150 ms focus cache and unavoidable race | immediate target recheck, no replay, supervised live test before W15 |
| OD10 | native input described as hardware | clarify synthesized OS input, verify ABI and UIPI failure before W15 |
| OD11 | source dry-run flag vs safer default | proposed default dry-run, explicit --live, independent stop before W15 |
| OD12 | camera backend shutdown and buffer size advisory | measure actual support; bounded failure, no busy wait before W03 (`ThreadedCamera` queries `CAP_PROP_BUFFERSIZE`/`FOURCC`/`FPS` into `CameraDiagnostics`, uses `_stop_event.wait` bounded retries, and raises explicit `STOPPED` `TimeoutError` on hung drivers; see `ADR-003`) |
| OD13 | dependency/model API availability and redistribution | inspect installed environment, verify local model license/hash before W07 (W01 verified `.venv`: `Python 3.14.7`, `numpy==2.5.5`, `opencv-python==5.1.0.95`, `pytest==9.2.0` pinned in `requirements.txt`; operator installed `mediapipe` in `.venv` prior to W02 — record exact version & API surface via `pip show mediapipe` before pinning and verify local `.task` model license/checksum before W07) |
| OD14 | phase 5 CLAHE '0 ms overhead' | measure brightness check and bypass costs before W18 |
| OD15 | recording failure snapshots, titles, trajectories | consent, anonymization, retention and ethics approval before collection |
| OD16 | source benchmark folder locations | root benchmarks for labs, package only reusable profiler if needed; proposed in `docs/adr/ADR-001-week1-contracts-and-benchmark-layout.md` (no benchmark folder created in W01), pending human approval |
| OD17 | assistive ergonomics and accessibility of fist/other gestures | participant feedback and alternative stop, no clinical claims |
| OD18 | real input with headless UI | prohibit until independent stop and status validated |
| OD19 | optional packaging vs core offline delivery | confirm core source release and capstone scope |
| OD20 | source mutable `@dataclass` vs baseline `@dataclass(frozen=True)` and 2x2 grid mixed tile geometry | W01 uses `frozen=True` `CameraFrame` (constructor-compatible with source, enforces R05) and letterboxes 400x400 ROI tiles inside 640x480 quadrants to avoid aspect distortion or source buffer mutation; see `ADR-001`, pending human confirmation |

All decisions open; proposed safeguards are not represented as source requirements or approved changes. Original BTech proposal not supplied, so verify alignment with supervisor before accepting changes.
