# ADR-001 — Week 1 Phase-Scoped Contracts, Dependency Pinning Hold, and Benchmark Directory Layout
Status: proposed
Date and owner: 2026-12-12 / Principal CV & Systems Engineering Agent
Context and requirement IDs: PR-01, PR-17, R03, R05, R21, R22, R23, R24, OD13, OD16

## Options considered
1. **Contracts scope (`atlas_assist/contracts.py`)**:
   - Option A: Copy all Phase 1–4 + proposed safety dataclasses from `docs/reference/contracts.py` immediately in Week 1.
   - Option B: Define only Phase 1 `CameraFrame` (`@dataclass(frozen=True)`) in `atlas_assist/contracts.py`, introducing Phase 2–4 contracts at their respective Phase Kickoffs after open decisions (`OD03`, `OD06`, `OD08`, `OD09`) are approved.
2. **Benchmark directory ambiguity (`OD16`)**:
   - Option A: Create both root `benchmarks/` and package `atlas_assist/benchmarks/` immediately.
   - Option B: Standardize on root `benchmarks/` for weekly standalone CLI experiments and evaluation scripts (Weeks 3, 5–10, 12, 16, 19), creating `atlas_assist/benchmarks/` only if the optional Week 17 reusable `profiler.py` capstone module is approved.
3. **Dependency pinning (`requirements.txt`, `R21`, `OD13`)**:
   - Option A: Write unverified guessed version pins into `requirements.txt`.
   - Option B: Configure `pyproject.toml` (`requires-python = ">=3.10"`, `pytest` discovery) now, and hold `requirements.txt` exact version pins until the host Python runtime and installed wheel compatibility (specifically MediaPipe Windows wheel availability per Python minor version) are executed and verified.

## Decision and rationale
Adopt **Option B** across all three items:
- `atlas_assist/contracts.py` contains only `@dataclass(frozen=True) class CameraFrame`, preserving constructor compatibility with `docs/reference/CV101_PROMPT_PACKS.md` while enforcing `R05` attribute immutability from `docs/reference/contracts.py` and avoiding speculative Phase 2–4 coupling (`R03`, `R22`).
- Root `benchmarks/` is designated as the sole location for standalone weekly benchmark/lab scripts (`OD16`), with neither directory created prematurely in Week 1.
- Exact `requirements.txt` version pins are deferred until host shell execution is restored (`BLK-001`), upholding `R21` ("Pin tested dependencies") and `R23` ("Never fabricate... test outcomes").

## Five-philosophy alignment
- **Ousterhout**: Keeps Phase 1 interfaces minimal and deep; prevents premature coupling to unapproved downstream contracts.
- **Unix**: Explicit failure and truthful dependency state rather than unverified lockfiles.
- **Systemantics**: Builds and verifies the smallest working sensing slice first without speculative directories.
- **SICP**: Separates pure `uint8` tensor views/conversions (`slice_centered_roi`, `convert_roi_color_spaces`, `build_diagnostic_grid`) from stateful camera/GUI lifecycle (`run_frame_inspector`).
- **DDIA**: Enforces immutable-by-contract snapshots (`frozen=True` dataclasses and non-mutating diagnostic rendering).

## Safety/privacy implications
- Week 1 contains zero OS input dispatch, zero network calls, and persists zero camera images or window titles (`R02`, `R11`, `R18`).
- Camera handles and HighGUI windows are unconditionally released in `finally` blocks on normal exit (`q`/`ESC`/window close) or camera/frame faults (`R12`).

## Trade-offs and rejected alternatives
- Deferring `requirements.txt` adds one explicit bootstrap step once host PowerShell `%PATH%` is repaired, which is preferable to committing untested dependency pins that may conflict with the host Python minor version (`mediapipe` wheel constraints).

## Verification and rollback
- Verify via `pytest tests/test_week1_tensors.py` and supervised live webcam run `python -m atlas_assist.sensing.frame_inspector` once `BLK-001` is resolved.
- Rollback: revert `atlas_assist/`, `tests/test_week1_tensors.py`, and `pyproject.toml`.

## Approval and evidence
- **W01 verified evidence (2026-12-12)**:
  - Environment: Windows (`win32`), `.venv` with `Python 3.14.7`, `numpy==2.5.5`, `opencv-python==5.1.0.95`, `pytest==9.2.0` (pinned in `requirements.txt`).
  - Unit tests: `python -m pytest -v tests` -> **24 passed in 1.75s** (`0` failed, `0` skipped, `0` warnings).
  - Hardware check: `python -m atlas_assist.sensing.frame_inspector` -> `CAP_DSHOW`, `640x480`, `(480, 640, 3)` `uint8`, `(400, 400, 3)` zero-copy ROI (`roi_shares_memory: True`), 2x2 `UI02` diagnostic grid verified.
- ADR status remains `proposed` pending human sign-off on `OD16` and `OD20`.
