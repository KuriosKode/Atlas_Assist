# ATLAS-Assist

**Adaptive Tracking and Landmark Action System for Assistive Input** — a Windows, CPU-only, offline computer-vision assistive input prototype. One webcam, one hand, five low-strain gestures, and context-aware keyboard/mouse control across desktop applications.

## Features

- **5-Subsystem Real-Time Pipeline (CPU-only, Offline)**:
  - **Sensing**: Decoupled multithreaded webcam capture (`ThreadedCamera`) + MediaPipe 21-point 3D hand landmark extraction (`LandmarkExtractor`, local `models/hand_landmarker.task`).
  - **Filtering & Geometry**: Vectorized One Euro (`1€`) adaptive low-pass filter (`OneEuroFilterND`) + wrist-centered, palm-scale-normalized 3D flexion angles and pinch ratio (`HandNormalizer`).
  - **Gesture Recognition**: Low-strain 5-gesture geometric classifier (`GestureClassifier`) with dual-threshold hysteresis to prevent flicker.
  - **Midas Touch Mitigation**: Deterministic, monotonic-time `ReliabilityStateMachine` requiring a `500 ms` `CLOSED_FIST` engagement gate, `160 ms` continuous action persistence, single-edge actuation, `500 ms` cooldown lockout, and `8.0 s` auto-idle timeout.
  - **OS Context & Hardware Dispatch**: Asynchronous `150 ms` foreground window monitor (`OSContextMonitor`) + declarative JSON profiles (`default_profiles.json`) + 64-bit compatible native Win32 `SendInput` scan-code dispatcher (`ActionDispatcher`).
- **Status Overlay**: Compact header bar showing color-coded FSM state (`IDLE` = Slate Gray, `ARMED` = Amber, `ACTUATED` = Emerald Green, `COOLDOWN` = Cyan), `GATE 500ms` and `HOLD 160ms` progress bars, active OS app, active gesture, last dispatched command, live FPS, and latency (ms).
- **Safe Testing Modes**: `--dry-run` (disables live OS keystrokes/clicks), `--mini-hud` (compact HUD-only bar without the full webcam feed), and `--headless` (no preview window).

## Architecture

```text
ThreadedCamera -> LandmarkExtractor -> OneEuroFilterND -> HandNormalizer
  -> GestureClassifier -> ReliabilityStateMachine + OSContextMonitor
  -> ActionDispatcher (Win32 SendInput) -> StatusOverlay
```

## Gesture Vocabulary & Default Profiles

`CLOSED_FIST` is reserved for the **Engagement / Disarm Gate** (hold `500 ms` to toggle `IDLE` ↔ `ARMED`).

| Gesture | `chrome.exe` | `powerpnt.exe` | `vlc.exe` | `default` |
|---|---|---|---|---|
| `CLOSED_FIST` | Engage / Disarm | Engage / Disarm | Engage / Disarm | Engage / Disarm |
| `INDEX_POINT` | Scroll Down (`PageDown`) | Next Slide (`Right`) | Volume Up (`Ctrl+Up`) | Scroll Down (`PageDown`) |
| `VICTORY_V` | Scroll Up (`PageUp`) | Previous Slide (`Left`) | Volume Down (`Ctrl+Down`) | Scroll Up (`PageUp`) |
| `THUMB_INDEX_PINCH` | Left Click | Start/Advance (`Space`) | Seek Forward (`Alt+Right`) | Left Click |
| `OPEN_PALM` | Browser Back (`Alt+Left`) | Black Screen Toggle (`B`) | Play/Pause (`Space`) | Play/Pause (`MediaPlayPause`) |

Profiles live in [atlas_assist/profiles/default_profiles.json](atlas_assist/profiles/default_profiles.json).

## Requirements

- Windows 64-bit
- Python 3.10+ (verified on Python 3.14.7 in `.venv`)
- A local MediaPipe `hand_landmarker.task` file placed at `models/hand_landmarker.task` (or set via `ATLAS_HAND_LANDMARKER_MODEL`)

## Setup

```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
pip install mediapipe
```

## Usage

Always test safely with `--dry-run` first:

```powershell
# Safe dry-run with full webcam + StatusOverlay
.\.venv\Scripts\python.exe -m atlas_assist.main_atlas --dry-run

# Safe dry-run with compact HUD-only bar (no webcam feed)
.\.venv\Scripts\python.exe -m atlas_assist.main_atlas --dry-run --mini-hud

# Live OS control (dispatches real Win32 SendInput events)
.\.venv\Scripts\python.exe -m atlas_assist.main_atlas
```

### CLI Options

| Flag | Default | Description |
|---|---|---|
| `--dry-run` | `False` | Disable OS `SendInput` keystrokes/clicks and log actions safely |
| `--mini-hud` | `False` | Show only the compact `StatusOverlay` bar without the full webcam feed |
| `--headless` | `False` | Disable the OpenCV preview window |
| `--min-cutoff` | `1.0` | One Euro Filter `min_cutoff` in Hz |
| `--beta` | `0.05` | One Euro Filter speed coefficient `beta` |
| `--camera-index` | `0` | OpenCV camera device index |
| `--profiles` | `atlas_assist/profiles/default_profiles.json` | Path to JSON gesture profiles |
| `--max-frames` | `0` | Optional frame cap for automated runs (`0` = unlimited) |

Press **`q`**, **`ESC`**, or **`Ctrl+C`** to exit cleanly.

## Verification

Run the unit test suite and Phase 4 MVP verification script:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe benchmarks\verify_phase4_mvp.py
```

Latest verified results:
- **Unit tests**: `155 passed in 14.50s`
- **MVP pipeline benchmark (`500` frames)**:
  - `one_euro`: mean `0.093 ms` | p95 `0.121 ms`
  - `normalizer`: mean `0.428 ms` | p95 `0.608 ms`
  - `classifier`: mean `0.174 ms` | p95 `0.251 ms`
  - `state_machine`: mean `0.010 ms` | p95 `0.018 ms`
  - `overlay`: mean `1.207 ms` | p95 `1.730 ms`
  - `total`: mean `1.911 ms` | p95 `2.710 ms` (**523.3 FPS** effective pipeline throughput, target >= 30.0 FPS)

For manual demo sign-off, see [docs/PHASE4_QA_CHECKLIST.md](docs/PHASE4_QA_CHECKLIST.md).

## Project Structure

```text
atlas_assist/
  contracts.py                 # Typed frozen inter-module contracts & enums
  main_atlas.py                # Full 5-subsystem CLI entrypoint & AtlasPipeline
  sensing/                     # ThreadedCamera, LandmarkExtractor, spatial filters
  filtering/                   # Vectorized OneEuroFilterND
  geometry/                    # HandNormalizer (translation & scale invariant)
  gestures/                    # GestureClassifier (5 gestures + hysteresis)
  core/                        # ReliabilityStateMachine (Midas Touch mitigation)
  os_context/                  # OSContextMonitor (Win32 foreground polling)
  dispatch/                    # ActionDispatcher & 64-bit Win32 SendInput structs
  profiles/                    # Declarative per-app JSON profiles
  ui/                          # StatusOverlay & TelemetryHUD
benchmarks/                    # Phase 1–4 benchmarks & verify_phase4_mvp.py
docs/                          # Architecture, ADRs, QA checklist, roadmap
tests/                         # Pytest unit & integration suite
```

## Documentation

- [rules.md](rules.md) — engineering constitution
- [AGENTS.md](AGENTS.md) — agent operating protocol
- [docs/INDEX.md](docs/INDEX.md) — documentation index
- [docs/PHASE4_QA_CHECKLIST.md](docs/PHASE4_QA_CHECKLIST.md) — manual demo QA checklist
- [PROGRESS.md](PROGRESS.md) — weekly progress log
