# CV101 Vibe Coding Playbook & Prompt Packs: Building ATLAS-Assist

A complete, phase-by-phase and week-by-week **vibe coding prompt library** for building **ATLAS-Assist (Adaptive Tracking and Landmark Action System for Assistive Input)** from scratch over the 16-week core curriculum (Months 1–4) plus the optional 4-week capstone extension (Month 5).

Every prompt below is engineered to be copied directly into an AI coding assistant (such as Cursor, Windsurf, GitHub Copilot Chat, or Gemini in your IDE) while keeping your codebase modular, strictly offline, and locked to the $\ge 30\text{ FPS}$ CPU performance budget defined in your BTech ICT proposal.

## How to Vibe Code ATLAS-Assist Without Breaking Your Architecture

Vibe coding fails when you ask an AI to "build the whole app in one file." Instead, follow this **4-step weekly loop**:

1. **Pin the Master Context Prompt** (below) as your project rules file (e.g., `.cursorrules`, `.github/copilot-instructions.md`, or the first message of every new coding chat).
2. **Run the Phase Kickoff Prompt** once at the start of each month to lock in folder structure and shared Python dataclasses.
3. **Run the Weekly Build Prompt** (Wed–Thu), test it on your real webcam, and then run the **Weekly Verification / Test Prompt** (Fri).
4. **Never move to the next week** until the current week's acceptance criteria pass on real hardware.

### Master Project Context Prompt (Pin to Your IDE Rules File)

```text
You are the Principal Computer Vision & Systems Engineer helping our BTech ICT team build ATLAS-Assist (Adaptive Tracking and Landmark Action System for Assistive Input) in Python 3.10+ on Windows.

STRICT ARCHITECTURAL CONSTRAINTS:
1. 100% Offline & Local CPU: Never use cloud APIs, remote servers, or heavy GPU-only models. All vision runs locally via OpenCV and Google MediaPipe Hands (21 3D landmarks x, y, z) targeting >= 30 FPS (<= 33.3 ms frame budget) on commodity CPUs.
2. Modular Package Design: Keep every subsystem decoupled inside `atlas_assist/` (`sensing/`, `geometry/`, `filtering/`, `gestures/`, `core/`, `os_context/`, `dispatch/`, `ui/`, `profiles/`, `benchmarks/`). Never dump logic into one monolithic script.
3. Clean Python Standards: Use type hints, `@dataclass` for inter-module contracts, `time.monotonic()` for state timers, `time.perf_counter()` for latency benchmarks, and `threading.Lock` for shared state.
4. Native Windows Control: Use `ctypes.windll.user32` (`GetForegroundWindow`, `GetWindowThreadProcessId`, `SendInput` with hardware scan codes) rather than slow or unreliable high-level GUI wrappers when building OS context and dispatch modules.
5. Accessibility First: Optimize for motor-impaired users (including 4–6 Hz Parkinsonian tremors and "Gorilla Arm" fatigue). Always respect the 5-gesture vocabulary, the One Euro (1€) Filter, and the Reliability State Machine (Engagement Gate, Temporal Persistence, Action Cooldown).

Before writing code, briefly state which files you will create or edit and verify their input/output dataclass contracts. Keep code clean, readable, and immediately runnable.
```

## Phase & Week Master Roadmap

| Phase | Weeks | ATLAS-Assist Subsystem | Target Files | Milestone Verification Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Visual Sensing & Video I/O** | Weeks 1–4 | Subsystem 1A (Async OpenCV Capture) | `frame_inspector.py`, `telemetry_hud.py`, `threaded_camera.py`, `spatial_filters.py` | Sustained $\ge 30\text{ FPS}$ with `< 0.2 ms` consumer frame retrieval under simulated 22 ms load |
| **Phase 2: Deep 3D Landmarks & Geometry** | Weeks 5–8 | Subsystem 1B (MediaPipe Hands) | `classical_contour_hand.py`, `iou_nms_demo.py`, `landmark_extractor.py`, `hand_normalizer.py` | 21 $(x, y, z)$ landmarks streamed at $\ge 30\text{ FPS}$; normalized features invariant within $\pm 3\%$ from 30–80 cm |
| **Phase 3: Tremor Filtering & 5 Gestures** | Weeks 9–12 | Subsystem 2 (1€ Filter & Classifier) | `trajectory_recorder.py`, `one_euro_filter.py`, `classifier.py`, `eval_classifier.py` | 5 Hz tremor attenuated during dwell with near-zero sweep lag; 5-gesture accuracy $\ge 95\%$ |
| **Phase 4: Reliability FSM & Win32 OS Dispatch** | Weeks 13–16 | Subsystems 3, 4 & 5 (Core 4-Month MVP) | `state_machine.py`, `window_monitor.py`, `sendinput_dispatcher.py`, `main_atlas.py` | 0% Midas Touch false triggers in 10-min casual test; live switching across Chrome, PowerPoint, VLC |
| **Phase 5: Hardening, Evaluation & Packaging** | Weeks 17–20 | Optional Month 5 Capstone Track | `profiler.py`, `clahe_enhancer.py`, `ablation_benchmark.py`, `calibration_ui.py`, `build_exe.spec` | $\ge 30\text{ FPS}$ on budget CPU, CLAHE low-light fallback, thesis charts, standalone offline `.exe` |

## Phase 1 (Month 1, Weeks 1–4): Visual Sensing & Multithreaded Video I/O

### Phase 1 Kickoff Prompt (Scaffold & Contracts)

```text
Let's kick off Phase 1 of ATLAS-Assist (Visual Sensing & Multithreaded Video I/O).
Create the initial repository structure:
- `atlas_assist/__init__.py`
- `atlas_assist/contracts.py` containing a `@dataclass` named `CameraFrame(frame_id: int, timestamp: float, bgr: np.ndarray, rgb: np.ndarray)`
- `atlas_assist/sensing/__init__.py`
- `atlas_assist/ui/__init__.py`
- `requirements.txt` pinned to clean compatible versions of `opencv-python`, `numpy`, `mediapipe`, `matplotlib`, `psutil`, and `pytest`.
- A `README.md` with setup instructions for a Windows Python 3.10+ virtual environment.

Keep all files minimal and ready for Week 1 development.
```

### Week 1 Prompt Pack: Image Tensors, Color Spaces & Zero-Copy ROI Slicing

**Build Prompt:**

```text
Implement `atlas_assist/sensing/frame_inspector.py` for Week 1.
Requirements:
1. Open the default webcam (`cv2.VideoCapture(0, cv2.CAP_DSHOW)` on Windows with fallback to default backend) at 640x480.
2. Slice a centered 400x400 Region of Interest (ROI) using NumPy array slicing as a zero-copy view (verify with `np.shares_memory(frame, roi)`).
3. Convert the ROI to `RGB` (for MediaPipe) and `HSV` (for lighting analysis) using `cv2.cvtColor`.
4. Display a 2x2 diagnostic grid showing: Original BGR with ROI rectangle, Cropped RGB (converted back for display), HSV Hue channel, and HSV Value (luminance) channel.
5. Print frame shape, dtype (`uint8`), min/max pixel values, and memory-sharing status once on startup. Exit cleanly on `q` or `ESC`.
```

**Test & Critique Prompt:**

```text
Write a pytest unit test in `tests/test_week1_tensors.py` that creates a synthetic (480, 640, 3) uint8 NumPy array, runs our ROI slicer and color converters, and asserts:
1. ROI shape is (400, 400, 3) and `np.shares_memory` is True.
2. BGR-to-RGB conversion swaps channel 0 and channel 2 without mutating the original BGR buffer.
3. No memory leaks or implicit float64 conversions occur.
```

### Week 2 Prompt Pack: Live Video Telemetry & Latency HUD

**Build Prompt:**

```text
Implement `atlas_assist/ui/telemetry_hud.py` for Week 2.
Requirements:
1. Create a `TelemetryHUD` class that tracks per-frame processing time (`dt_ms`) using `time.perf_counter()` and computes an exponentially smoothed rolling FPS (`alpha = 0.1`).
2. Add a method `draw(frame_bgr: np.ndarray, extra_status: str = "") -> np.ndarray` that renders a crisp, high-contrast top-left HUD bar showing: `FPS`, `Frame Latency (ms)`, `Resolution`, and `extra_status`.
3. Include a CLI demo (`if __name__ == "__main__":`) with a `--simulate-delay-ms` argument (default `0`). When I pass `--simulate-delay-ms 35`, sleep inside the main loop so I can visually observe webcam buffer lag and log 300 frames of latency statistics (mean, p95, p99) to the terminal on exit.
```

**Verify Prompt:**

```text
Review `atlas_assist/ui/telemetry_hud.py` for any hidden allocations or slow OpenCV drawing calls. Confirm that `draw()` operates in under 0.5 ms per 640x480 frame and does not break if `dt` is zero on the first frame.
```

### Week 3 Prompt Pack: Subsystem 1A — Decoupled Multithreaded `ThreadedCamera`

**Build Prompt:**

```text
Implement Subsystem 1A in `atlas_assist/sensing/threaded_camera.py`.
Requirements:
1. Build a `ThreadedCamera` class implementing a Producer-Consumer pattern:
   - A background daemon thread continuously reads from `cv2.VideoCapture` (`640x480`, `CAP_PROP_BUFFERSIZE = 1`) and immediately overwrites the latest `CameraFrame` (from `atlas_assist/contracts.py`) under a `threading.Lock`.
   - Increment `frame_id` monotonically on every newly captured hardware frame.
   - Pre-convert `bgr` to `rgb` (`cv2.cvtColor`) once in the producer or lazily on demand, and support horizontal mirroring (`flip_horizontal: bool = True`) for natural webcam interaction.
2. Provide `read_latest(last_seen_id: int = -1) -> Optional[CameraFrame]` so the consumer never re-processes the same frame twice, and returns in < 0.2 ms.
3. Support Python context manager protocol (`__enter__`, `__exit__`) and a clean `stop()` method that joins the thread and releases the camera without hanging.
4. Write a benchmark script `benchmarks/bench_week3_threading.py` that compares single-threaded `VideoCapture` vs. `ThreadedCamera` under a simulated 22 ms inference load and prints mean FPS, consumer wait time (ms), and frames dropped.
```

**Debug & Stress Prompt:**

```text
Audit `ThreadedCamera` for thread safety and race conditions:
1. What happens if the webcam disconnects mid-stream? Add graceful retry/error handling instead of an infinite busy-wait loop.
2. Ensure returning `CameraFrame` does not allow the background thread to mutate the array while the consumer is reading it (use reference replacement rather than in-place buffer overwrite).
```

### Week 4 Prompt Pack: Spatial Filtering & Preprocessing Cost Benchmark

**Build Prompt:**

```text
Implement `atlas_assist/sensing/spatial_filters.py` for Week 4.
Requirements:
1. Create a lightweight benchmark utility comparing `cv2.GaussianBlur`, `cv2.medianBlur`, and `cv2.bilateralFilter` across kernel sizes (3, 5, 9) on live frames from `ThreadedCamera`.
2. Measure and print exact execution time in milliseconds per frame (mean over 200 frames) for each filter and kernel size, alongside a visual side-by-side preview toggleable by keyboard keys (`1` Raw, `2` Gaussian, `3` Median, `4` Bilateral).
3. Add a summary printout showing which filters fit within a 3 ms preprocessing budget (leaving >= 30 ms for MediaPipe inference + filtering + dispatch).
```

### Phase 1 Integration & Verification Prompt

```text
Run a Phase 1 code audit across `atlas_assist/contracts.py`, `threaded_camera.py`, and `telemetry_hud.py`.
Write a single integration script `benchmarks/verify_phase1.py` that runs `ThreadedCamera` + `TelemetryHUD` for 10 seconds and asserts:
- Average FPS >= 28 FPS (or hardware camera max)
- Consumer `read_latest()` latency < 0.5 ms
- Zero duplicate `frame_id` values processed
- Clean shutdown with zero dangling threads (`threading.active_count() == 1`).
```

## Phase 2 (Month 2, Weeks 5–8): Deep 3D Landmarks & Geometric Normalization

### Phase 2 Kickoff Prompt (Landmark Data Contracts)

```text
Let's start Phase 2 of ATLAS-Assist (Classical Baseline, Deep Learning 3D Landmarks & Geometric Normalization).
Update `atlas_assist/contracts.py` to add two immutable dataclasses:
1. `HandLandmarks`:
   - `frame_id: int`
   - `timestamp: float`
   - `detected: bool`
   - `handedness: str` ("Left", "Right", or "None")
   - `confidence: float`
   - `coords_norm: Optional[np.ndarray]` — shape `(21, 3)`, `float32`, MediaPipe normalized image coordinates [0, 1] with relative depth z.
2. `NormalizedHandFeatures`:
   - `timestamp: float`
   - `rel_coords: np.ndarray` — shape `(21, 3)` wrist-centered and palm-scale normalized
   - `palm_scale: float` — Euclidean norm `||L_9 - L_0||`
   - `finger_curl_angles: dict[str, float]` — flexion angles in degrees for thumb, index, middle, ring, pinky
   - `pinch_ratio: float` — normalized distance `||L_4 - L_8|| / palm_scale`

Create `atlas_assist/geometry/__init__.py` and ensure existing Phase 1 tests still pass.
```

### Week 5 Prompt Pack: Classical HSV + Convex Hull Baseline (Thesis Failure Study)

**Build Prompt:**

```text
Implement a standalone classical baseline in `benchmarks/classical_contour_hand.py` for Week 5.
Requirements:
1. Capture frames from `ThreadedCamera`, apply Gaussian blur, convert to HSV, and threshold skin tones with interactive OpenCV trackbars (`H_min/max`, `S_min/max`, `V_min/max`).
2. Clean the binary mask using morphological opening and closing (`cv2.morphologyEx`).
3. Extract the largest contour (`cv2.findContours`), compute its convex hull (`cv2.convexHull`) and convexity defects (`cv2.convexityDefects`), and estimate the number of extended fingers using the law of cosines on defect triangles.
4. Add a hotkey (`l`) that logs failure snapshots and lighting metadata (mean HSV Value, contour area jitter) to `benchmarks/week5_classical_failures.csv` so we have quantitative evidence for our BTech thesis explaining why classical HSV segmentation fails compared to MediaPipe.
```

### Week 6 Prompt Pack: Pure NumPy IoU & Non-Maximum Suppression (NMS) Lab

**Build Prompt:**

```text
Implement an educational utility `benchmarks/iou_nms_demo.py` for Week 6 to solidify CNN object detection concepts (BlazePalm).
Requirements:
1. Write vectorized NumPy functions `compute_iou(box, boxes)` and `non_max_suppression(boxes, scores, iou_threshold=0.45)` from scratch without calling OpenCV's built-in NMS.
2. Generate 15 synthetic overlapping palm bounding boxes with confidence scores around two simulated hands, run your NMS function, and draw a side-by-side Matplotlib figure showing "Before NMS" vs. "After NMS" with IoU annotations.
3. Include unit tests verifying edge cases: zero overlap (IoU = 0.0), identical boxes (IoU = 1.0), and empty input list.
```

### Week 7 Prompt Pack: Subsystem 1B — MediaPipe 21-Point 3D Landmark Extractor

**Build Prompt:**

```text
Implement Subsystem 1B in `atlas_assist/sensing/landmark_extractor.py` using Google MediaPipe Hands (`mediapipe.tasks.python.vision.HandLandmarker` or `mp.solutions.hands` — check which API is installed in our environment and support it cleanly with automatic local `.task` model path handling if using the Tasks API).
Requirements:
1. Wrap initialization in a `LandmarkExtractor` class configured for `num_hands=1` (single dominant assistive hand), `min_detection_confidence=0.7`, and `min_tracking_confidence=0.6`.
2. Method `process(frame: CameraFrame) -> HandLandmarks` must return our `HandLandmarks` contract with a `(21, 3)` `float32` NumPy array.
3. Keep visualization completely separate in a helper `draw_landmarks_overlay(frame_bgr, hand_landmarks)` so headless production runs spend zero CPU cycles drawing skeletons.
4. Create a runnable demo `benchmarks/demo_week7_landmarks.py` connecting `ThreadedCamera` -> `LandmarkExtractor` -> `TelemetryHUD` and printing average inference latency (ms) and FPS.
```

**Optimization Prompt:**

```text
Profile `LandmarkExtractor.process()` over 300 frames. Verify that:
1. We are not copying the RGB image unnecessarily (pass read-only contiguous arrays).
2. If inference takes > 20 ms on CPU, add an optional `inference_scale: float = 0.75` parameter that downscales the input frame prior to MediaPipe inference while preserving normalized [0, 1] output coordinates.
```

### Week 8 Prompt Pack: Scale- & Translation-Invariant Geometric Normalizer

**Build Prompt:**

```text
Implement `atlas_assist/geometry/hand_normalizer.py` for Week 8.
Requirements:
1. Build a `HandNormalizer` class with `extract(landmarks: HandLandmarks) -> Optional[NormalizedHandFeatures]`.
2. Perform translation invariance by subtracting wrist coordinate `L_0` from all 21 points: `rel = coords - coords[0]`.
3. Perform scale invariance by dividing by palm reference length `palm_scale = np.linalg.norm(coords[9] - coords[0])` (guard against division by zero with epsilon `1e-6`).
4. Compute 3D vector dot-product flexion angles (in degrees, 0° = fully straight, 180° = fully curled) for each finger using its MCP, PIP, and TIP joints (and CMC-MCP-IP-TIP for the thumb).
5. Compute `pinch_ratio = np.linalg.norm(coords[4] - coords[8]) / palm_scale`.
6. Add a live distance-invariance test script `benchmarks/test_week8_invariance.py` that displays live finger curl angles and `pinch_ratio` on screen while I move my hand from 30 cm to 75 cm away from the webcam.
```

### Phase 2 Integration & Verification Prompt

```text
Write `tests/test_phase2_geometry.py` using synthetic 21-point hand coordinates to mathematically prove that `HandNormalizer.extract()`:
1. Produces identical `finger_curl_angles` and `pinch_ratio` (within 1e-4) when the hand is translated anywhere in the frame.
2. Produces identical `finger_curl_angles` and `pinch_ratio` (within 1e-4) when the hand is uniformly scaled by 0.5x or 2.5x (simulating 30 cm vs. 80 cm camera distance).
```

## Phase 3 (Month 3, Weeks 9–12): Adaptive Tremor Filtering & 5-Gesture Vocabulary

### Phase 3 Kickoff Prompt (Filtering & Gesture Contracts)

```text
Let's start Phase 3 of ATLAS-Assist (Tremor Attenuation via the One Euro 1€ Filter & Low-Strain 5-Gesture Classification).
Update `atlas_assist/contracts.py` to add:
1. `GestureType(Enum)`: `NONE`, `CLOSED_FIST`, `OPEN_PALM`, `INDEX_POINT`, `THUMB_INDEX_PINCH`, `VICTORY_V`.
2. `GesturePrediction`:
   - `timestamp: float`
   - `gesture: GestureType`
   - `confidence: float`
   - `pointer_xy: tuple[float, float]` — filtered normalized (x, y) of index fingertip `L_8` (or palm center `L_9`) for cursor tracking.

Create `atlas_assist/filtering/__init__.py` and `atlas_assist/gestures/__init__.py`.
```

### Week 9 Prompt Pack: Trajectory Recorder, Tremor Simulator & Static EMA Benchmark

**Build Prompt:**

```text
Implement `benchmarks/week9_tremor_ema.py` for Week 9.
Requirements:
1. Record a 20-second live CSV trace of raw index-fingertip coordinates `L_8` `(timestamp, x, y, z)` from `ThreadedCamera` + `LandmarkExtractor` while I hold my hand still for 10s and sweep rapidly left-right for 10s.
2. Add a synthetic Parkinsonian tremor generator `inject_tremor(coords, timestamps, freq_hz=5.0, amplitude=0.015)` that overlays realistic 4–6 Hz sinusoidal + Gaussian jitter onto recorded trajectories for reproducible testing.
3. Implement a static first-order Exponential Moving Average (EMA) filter with `alpha = 0.1`, `0.3`, and `0.7`.
4. Plot a 2-panel Matplotlib figure comparing Raw+Tremor vs. Static EMA (`alpha=0.1` vs `0.7`), annotating stationary RMSE (jitter) and step-response phase lag (ms). Save the PNG to `benchmarks/week9_static_ema_tradeoff.png`.
```

### Week 10 Prompt Pack: Subsystem 2 — Vectorized One Euro ($1€$) Filter

**Build Prompt:**

```text
Implement Subsystem 2 in `atlas_assist/filtering/one_euro_filter.py` strictly following Géry Casiez, Nicolas Roussel & Daniel Vogel (CHI 2012).
Requirements:
1. Build a vectorized `OneEuroFilterND` class (supporting a full `(21, 3)` float32 NumPy landmark array in a single pass with zero Python loops over joints):
   - Parameters: `min_cutoff: float = 1.0`, `beta: float = 0.05`, `d_cutoff: float = 1.0`.
   - Helper `_smoothing_factor(t_e: float, cutoff: np.ndarray | float) -> np.ndarray | float`:
     `r = 2 * np.pi * cutoff * t_e; return r / (r + 1.0)`
   - On each call `filter(x: np.ndarray, timestamp: float) -> np.ndarray`:
     1. Compute dynamic sample period `t_e = max(timestamp - self.t_prev, 1e-4)`.
     2. Compute raw derivative `dx = (x - self.x_prev) / t_e` and smooth it with `d_cutoff` to get `dx_hat`.
     3. Compute speed-adaptive cutoff `cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)`.
     4. Smooth `x` using `cutoff` to produce `x_hat`, update state, and return `x_hat`.
   - Add a `reset()` method to clear filter memory whenever tracking is lost so re-entry never causes a velocity spike.
2. Build an interactive tuning script `benchmarks/tune_one_euro.py` with OpenCV trackbars for `min_cutoff` (0.1–5.0 Hz) and `beta` (0.00–0.20) displaying raw red landmarks vs. 1€-filtered green landmarks in real time, plus a Matplotlib comparison against Week 9's static EMA CSV.
```

**Unit Test Prompt:**

```text
Write `tests/test_one_euro_filter.py` to verify:
1. Stationary 5 Hz tremor input is attenuated by > 75% (RMSE reduction) when `min_cutoff=1.0, beta=0.05`.
2. Rapid ramp movement produces < 25 ms phase lag compared to > 150 ms for static EMA (`alpha=0.1`).
3. Calling `reset()` prevents NaN or huge derivative spikes after a 2-second tracking dropout.
```

### Week 11 Prompt Pack: Low-Strain 5-Gesture Geometric Classifier

**Build Prompt:**

```text
Implement `atlas_assist/gestures/classifier.py` for Week 11.
Requirements:
1. Build a `GestureClassifier` class with `predict(features: NormalizedHandFeatures, filtered_coords: np.ndarray) -> GesturePrediction`.
2. Classify the 5 ergonomic, low-fatigue ATLAS-Assist gestures using `finger_curl_angles` and `pinch_ratio`:
   - `CLOSED_FIST`: all 4 main fingers curled (> 110°) and thumb tucked (serves as the Engagement Gate).
   - `OPEN_PALM`: all 5 fingers extended (< 45°).
   - `INDEX_POINT`: index extended (< 45°), middle/ring/pinky curled (> 100°).
   - `THUMB_INDEX_PINCH`: `pinch_ratio < 0.22` while middle/ring/pinky are relaxed/extended.
   - `VICTORY_V`: index and middle extended (< 45°), ring and pinky curled (> 100°), with visible separation between `L_8` and `L_12`.
   - `NONE`: any ambiguous transitional posture.
3. Compute a heuristic `confidence` score [0.0, 1.0] based on margin from decision thresholds.
4. Expose `pointer_xy` from the 1€-filtered index tip (`L_8`) or palm center (`L_9`).
```

### Week 12 Prompt Pack: Hysteresis Stabilization & 6x6 Confusion Matrix Evaluator

**Build Prompt:**

```text
Upgrade `atlas_assist/gestures/classifier.py` and build `benchmarks/eval_classifier.py` for Week 12.
Requirements:
1. Add dual-threshold hysteresis inside `GestureClassifier` (e.g., entering `THUMB_INDEX_PINCH` requires `pinch_ratio < 0.20`, while releasing it requires `pinch_ratio > 0.26`; similarly add a 12° deadband on finger curl thresholds) so noisy boundary frames never flicker rapidly between classes.
2. Build `benchmarks/eval_classifier.py`, an interactive data-collection and evaluation tool that prompts the user to hold each of the 5 gestures + `NONE` for 3 seconds each, records predictions on both RAW landmarks and 1€-FILTERED landmarks, and outputs:
   - Per-class Precision, Recall, and F1-score
   - A clean 6x6 confusion matrix heatmap saved as PNG
   - Total gesture-flicker count (class switches per second) comparing Raw vs. 1€-Filtered input.
```

### Phase 3 Integration & Verification Prompt

```text
Review the complete Phase 3 pipeline (`ThreadedCamera` -> `LandmarkExtractor` -> `OneEuroFilterND` -> `HandNormalizer` -> `GestureClassifier`).
Verify that:
1. `OneEuroFilterND.reset()` is automatically triggered whenever `HandLandmarks.detected` is False.
2. Total end-to-end processing time from `read_latest()` through `GestureClassifier.predict()` stays <= 25 ms on CPU.
```

## Phase 4 (Month 4, Weeks 13–16): Reliability State Machine & Win32 OS Dispatch (Core MVP)

### Phase 4 Kickoff Prompt (FSM & OS Context Contracts)

```text
Let's start Phase 4 of ATLAS-Assist (Reliability State Machine, Active OS Context Interception & Win32 Hardware Action Dispatch).
Update `atlas_assist/contracts.py` to add:
1. `SystemState(Enum)`: `IDLE`, `ARMED`, `ACTUATED`, `COOLDOWN`.
2. `StateSnapshot`:
   - `state: SystemState`
   - `active_gesture: GestureType`
   - `gate_progress: float` (0.0 to 1.0 fill bar for 500 ms Engagement Gate)
   - `persistence_progress: float` (0.0 to 1.0 fill bar for 160 ms Temporal Persistence)
   - `triggered_action: Optional[GestureType]` (non-None ONLY on the exact frame a transition into `ACTUATED` occurs)
3. `OSContext`:
   - `exe_name: str` (lowercased, e.g., `"chrome.exe"`, `"powerpnt.exe"`, `"vlc.exe"`, or `"default"`)
   - `window_title: str`
   - `hwnd: int`

Create `atlas_assist/core/__init__.py`, `atlas_assist/os_context/__init__.py`, `atlas_assist/dispatch/__init__.py`, and `atlas_assist/profiles/`.
```

### Week 13 Prompt Pack: Subsystem 5 — Reliability State Machine (Midas Touch Mitigation)

**Build Prompt:**

```text
Implement Subsystem 5 in `atlas_assist/core/state_machine.py`.
Requirements:
1. Build a deterministic `ReliabilityStateMachine` class using `time.monotonic()` (never frame counts alone, so timing stays exact even if FPS fluctuates):
   - Configurable thresholds from our proposal:
     - `engagement_gate_ms: float = 500.0` (holding `CLOSED_FIST` moves `IDLE` -> `ARMED`, or disarms `ARMED` -> `IDLE` if held again)
     - `temporal_persistence_ms: float = 160.0` (target action gesture must persist continuously to move `ARMED` -> `ACTUATED`)
     - `cooldown_ms: float = 500.0` (400–600 ms post-trigger lockout in `COOLDOWN` before returning to `ARMED`)
     - `auto_idle_timeout_s: float = 8.0` (automatically return `ARMED` -> `IDLE` if no hand is detected or no gesture occurs for 8 seconds)
2. Method `update(pred: GesturePrediction, hand_detected: bool) -> StateSnapshot`:
   - Emit `triggered_action = pred.gesture` on the exact single frame the machine enters `ACTUATED` (edge-triggered, never level-triggered).
   - If `hand_detected` is False during persistence buildup, immediately reset the persistence timer.
3. Write a comprehensive unit test suite `tests/test_state_machine.py` simulating:
   - Brief 80 ms involuntary spasm gestures (must NOT fire)
   - 500 ms `CLOSED_FIST` engagement followed by 170 ms `INDEX_POINT` (must fire ONCE, then block repeats during 500 ms cooldown)
   - 10 minutes of random incidental gestures while `IDLE` (must produce 0 triggers).
```

### Week 14 Prompt Pack: Subsystem 3 — Asynchronous Win32 OS Context Monitor & Profiles

**Build Prompt:**

```text
Implement Subsystem 3 in `atlas_assist/os_context/window_monitor.py` and `atlas_assist/profiles/default_profiles.json`.
Requirements:
1. Build `OSContextMonitor` running a lightweight daemon thread polling every 150 ms:
   - Call `ctypes.windll.user32.GetForegroundWindow()` to get `HWND`.
   - Call `ctypes.windll.user32.GetWindowThreadProcessId()` to get `PID`.
   - Resolve the process executable name (`psutil.Process(pid).name().lower()`, handling `AccessDenied` or `NoSuchProcess` gracefully by returning `"default"`).
   - Store the latest `OSContext` behind a `threading.Lock` with `get_context() -> OSContext`.
   - Support a non-Windows mock fallback so unit tests can still run on Linux/macOS if needed.
2. Create `atlas_assist/profiles/default_profiles.json` mapping our 5 gestures declaratively per app:
   - `chrome.exe`: `INDEX_POINT` -> scroll down / PageDown, `VICTORY_V` -> scroll up / PageUp, `THUMB_INDEX_PINCH` -> left click, `OPEN_PALM` -> browser back (`Alt+Left`).
   - `powerpnt.exe`: `INDEX_POINT` -> Next Slide (`Right`), `VICTORY_V` -> Previous Slide (`Left`), `THUMB_INDEX_PINCH` -> Start/Advance (`Space`), `OPEN_PALM` -> Black Screen Toggle (`B`).
   - `vlc.exe`: `OPEN_PALM` -> Play/Pause (`Space`), `INDEX_POINT` -> Volume Up (`Ctrl+Up`), `VICTORY_V` -> Volume Down (`Ctrl+Down`), `THUMB_INDEX_PINCH` -> Seek Forward (`Alt+Right`).
   - `default`: safe generic media/navigation bindings.
```

### Week 15 Prompt Pack: Subsystem 4 — Native Win32 `SendInput` Hardware Dispatcher

**Build Prompt:**

```text
Implement Subsystem 4 in `atlas_assist/dispatch/sendinput_dispatcher.py`.
Requirements:
1. Define exact 64-bit compatible Windows `ctypes` structures (`MOUSEINPUT`, `KEYBDINPUT`, `HARDWAREINPUT`, `INPUT_UNION`, `INPUT`) matching Microsoft's `winuser.h` specification (verify `ctypes.sizeof(INPUT)` is correct on 64-bit Windows!).
2. Implement low-level hardware synthesis methods using `ctypes.windll.user32.SendInput`:
   - `press_key_scancode(scancode: int, extended: bool = False)` (sends `KEYEVENTF_SCANCODE` down + short 15 ms hold + `KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP` up).
   - `press_hotkey(modifier_scancode: int, key_scancode: int)` (e.g., `Alt+Left`, `Ctrl+Up`).
   - `mouse_click_left()` and `move_cursor_normalized(x_norm: float, y_norm: float, margin: float = 0.15)` mapping an inner padded webcam box `[0.15, 0.85]` to full desktop coordinates `[0, 65535]` (`MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE`) so motor-impaired users never over-extend their arm.
3. Build `ActionDispatcher(profiles_path: str)` with `dispatch(gesture: GestureType, context: OSContext, dry_run: bool = False) -> str` that looks up the active app profile and executes the hardware scan code (or logs it safely when `dry_run=True`).
```

**Safety Audit Prompt:**

```text
Inspect `sendinput_dispatcher.py` carefully for Windows 64-bit `ctypes` pitfalls:
1. Confirm `wintypes.ULONG_PTR` (or `ctypes.c_ulonglong` on 64-bit / `c_ulong` on 32-bit) is used for `dwExtraInfo` so `sizeof(INPUT)` equals 40 bytes on x64 Windows (if it's wrong, `SendInput` silently returns 0).
2. Add a check on `SendInput`'s return value and log `ctypes.get_last_error()` if injection fails.
```

### Week 16 Prompt Pack: Core 4-Month MVP Integration (`main_atlas.py` & Status Overlay)

**Build Prompt:**

```text
Assemble the complete 4-month ATLAS-Assist application in `atlas_assist/main_atlas.py` and `atlas_assist/ui/status_overlay.py`.
Requirements:
1. Build `StatusOverlay` rendering a compact, high-visibility state bar showing:
   - Current FSM state color-coded (`IDLE` = Slate Gray, `ARMED` = Amber, `ACTUATED` = Emerald Green, `COOLDOWN` = Cyan)
   - Progress bar for the 500 ms Engagement Gate and 160 ms Temporal Persistence
   - Active OS Application (`chrome.exe`, `powerpnt.exe`, `vlc.exe`) and last dispatched command
   - Live FPS and latency (ms)
2. Build `main_atlas.py` orchestrating all 5 subsystems cleanly:
   `ThreadedCamera` -> `LandmarkExtractor` -> `OneEuroFilterND` -> `HandNormalizer` -> `GestureClassifier` -> `ReliabilityStateMachine` + `OSContextMonitor` -> `ActionDispatcher`.
3. Add CLI flags: `--dry-run` (disables OS keystrokes for safe testing), `--headless` (disables full webcam window), `--min-cutoff 1.0`, `--beta 0.05`.
4. Ensure `ESC`, `q`, or `Ctrl+C` cleanly stops `ThreadedCamera` and `OSContextMonitor` with zero hung threads.
```

### Phase 4 Integration & Verification Prompt (4-Month Core Demo)

```text
Create a guided verification script `benchmarks/verify_phase4_mvp.py` and a manual QA checklist for our 4-month demo:
1. Verify dry-run switching across `chrome.exe`, `powerpnt.exe`, and `vlc.exe` logs the exact expected scan codes.
2. Verify that holding `CLOSED_FIST` for 500 ms arms the system, casual hand waving while `IDLE` triggers 0 actions, and rapid repeated gestures respect the 500 ms cooldown.
3. Print an end-to-end latency breakdown confirming >= 30 FPS.
```

## Phase 5 (Month 5, Weeks 17–20 — Optional Capstone Track): Hardening, Evaluation & Packaging

### Phase 5 Kickoff Prompt (Production Hardening Spec)

```text
We are entering Phase 5 (Month 5 Capstone Track) of ATLAS-Assist. Our goals are:
1. Sub-millisecond stage-by-stage CPU profiling and headless tray optimization.
2. Conditional CLAHE illumination enhancement + occlusion safety recovery.
3. Automated 3-condition ablation benchmarking for our BTech thesis (Raw vs. 1€ Filter Only vs. Full ATLAS-Assist).
4. User calibration UI + 100% offline Windows `.exe` bundling via PyInstaller.

Create `atlas_assist/benchmarks/` and ensure all new modules plug cleanly into `main_atlas.py` via a centralized `AtlasConfig` dataclass.
```

### Week 17 Prompt Pack: Edge CPU Profiler & Headless Optimization

**Build Prompt:**

```text
Implement `atlas_assist/benchmarks/profiler.py` for Week 17.
Requirements:
1. Instrument every pipeline stage in `main_atlas.py` using `time.perf_counter_ns()`:
   `t_capture`, `t_mediapipe`, `t_one_euro`, `t_normalize_classify`, `t_fsm_dispatch`, and `t_ui_render`.
2. After running for 1,000 frames, output a clean summary table (mean, p95, p99 ms per stage + % of total 33.3 ms budget) and save a stacked bar chart PNG for our thesis.
3. Add a `--minimal-hud` mode that draws only a tiny 220x60 status pill instead of a 640x480 video feed, and measure the CPU % savings using `psutil.Process().cpu_percent()`.
```

### Week 18 Prompt Pack: Conditional CLAHE Low-Light Enhancer & Occlusion Guard

**Build Prompt:**

```text
Implement `atlas_assist/sensing/clahe_enhancer.py` and harden occlusion recovery in `state_machine.py` for Week 18.
Requirements:
1. Build `AdaptiveCLAHE(clip_limit=2.0, tile_grid_size=(8, 8), dark_threshold=65.0)`:
   - Compute fast mean luminance on a 4x downsampled grayscale frame (so the brightness check takes < 0.1 ms).
   - ONLY when mean brightness < `dark_threshold`, convert BGR to LAB, apply `cv2.createCLAHE` to the `L` channel, and convert back to RGB. When room lighting is normal, bypass CLAHE completely (0 ms overhead).
2. Add an occlusion grace timer (300 ms) in `main_atlas.py` / `ReliabilityStateMachine`: if hand detection drops for > 300 ms, reset `OneEuroFilterND` and force the state machine safely back to `IDLE` so hand re-entry never fires an accidental command.
```

### Week 19 Prompt Pack: 3-Condition Thesis Ablation Benchmark Suite

**Build Prompt:**

```text
Implement `benchmarks/ablation_benchmark.py` for Week 19 to generate empirical BTech thesis data.
Requirements:
1. Build a reproducible benchmark harness evaluating 3 conditions on recorded tremor + gesture sessions:
   - Condition A: Raw MediaPipe Landmarks (no filter, stateless triggering)
   - Condition B: 1€-Filtered Landmarks (no Reliability State Machine)
   - Condition C: Full ATLAS-Assist (1€ Filter + Engagement Gate + 160 ms Persistence + 500 ms Cooldown)
2. Compute and export a CSV + 3 publication-ready Matplotlib charts (300 DPI):
   - Chart 1: Stationary Tremor Attenuation (Coordinate RMSE in pixels across A vs. B/C)
   - Chart 2: Midas Touch Mitigation (Accidental Triggers per 10 Minutes across A vs. B vs. C)
   - Chart 3: End-to-End Frame Latency Histogram vs. 33.3 ms (30 FPS) target line.
```

### Week 20 Prompt Pack: Calibration Panel & 100% Offline Windows `.exe` Packaging

**Build Prompt:**

```text
Implement `atlas_assist/ui/calibration_panel.py` and `build_exe.spec` for Week 20.
Requirements:
1. Create a simple local Tkinter calibration dialog (launched via `--calibrate` or a button) allowing a user or clinician to adjust and save to `user_config.json`:
   - Tremor Filter Cutoff (`min_cutoff`: 0.3–3.0 Hz)
   - Speed Responsiveness (`beta`: 0.00–0.15)
   - Engagement Gate Dwell (`300–800 ms`)
   - Cooldown Lockout (`300–800 ms`)
   - Active Camera Index & Mirror Toggle.
2. Write a `PyInstaller` spec file (`build_exe.spec`) and PowerShell build script (`scripts/build_windows.ps1`) that bundles Python, OpenCV, MediaPipe's local `.tflite` / `.task` model binaries, and `default_profiles.json` into a standalone 100% offline Windows executable (`dist/ATLAS-Assist/ATLAS-Assist.exe`).
```

### Phase 5 Final Defense & Codebase Audit Prompt

```text
Perform a final pre-defense audit of the entire `atlas_assist/` repository:
1. Check every file for dead imports, hardcoded absolute paths, or internet-dependent calls (verify 100% offline compliance).
2. Generate a clean Architecture Overview section in `README.md` summarizing all 5 subsystems, exact latency numbers from `benchmarks/`, and instructions to run both the Python source and the offline `.exe`.
3. Generate 10 tough BTech viva/defense technical questions (covering the 1€ Filter math, BlazePalm vs. HSV contours, Midas Touch FSM timing, and Win32 SendInput scan codes) with concise, technically rigorous model answers grounded in our actual codebase.
```

## Universal Vibe-Coding Rescue Prompts

Keep these three emergency prompts handy whenever AI-generated code misbehaves during a weekly sprint:

### 1. Latency Bottleneck Rescue Prompt

```text
My ATLAS-Assist pipeline just dropped below 30 FPS (currently [INSERT FPS] FPS). Do NOT rewrite the architecture. Instead, add temporary `time.perf_counter()` timers around each step of the main loop, help me identify which single function is taking > 15 ms, and propose the smallest surgical fix to restore >= 30 FPS.
```

### 2. Win32 `ctypes` / `SendInput` Rescue Prompt

```text
`SendInput` is returning 0 or failing to trigger actions inside `[INSERT APP, e.g., powerpnt.exe]`. Inspect `atlas_assist/dispatch/sendinput_dispatcher.py` and check:
1. Exact byte alignment and `ctypes.sizeof(INPUT)` on 64-bit Windows (must be 40 bytes).
2. Whether `KEYEVENTF_EXTENDEDKEY` is required for arrow/navigation scan codes.
3. Whether the target app is running elevated (UIPI blocks non-admin `SendInput` to admin windows).
Fix only the struct/flag bug without altering the `ActionDispatcher` interface.
```

### 3. Anti-Hallucination & Scope Reset Prompt

```text
Pause. You introduced changes outside this week's scope (`Week [N]`). Revert any unrequested refactors, preserve our exact `@dataclass` contracts in `atlas_assist/contracts.py`, and implement ONLY the requirements for `[INSERT FILE NAME]`. Show a brief diff summary before editing.
```
