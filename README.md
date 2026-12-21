# ATLAS-Assist — Engineering baseline v1.0
Adaptive Tracking and Landmark Action System for Assistive Input. A Windows, CPU-only, offline computer-vision assistive input research prototype. One webcam, one hand, five gestures, app-aware keyboard/mouse input. Core curriculum: 16 weeks; optional capstone: weeks 17–20.

## Status
Design baseline only; no runnable application, dependencies, model binaries or hardware results supplied. Start with Week 1 after reviewing open decisions. Do not inject live input until the safety gates pass.

## Reading order
1. [rules.md](rules.md) — five-philosophy constitution.
2. [AGENTS.md](AGENTS.md) — agent operating protocol.
3. [Documentation index](docs/INDEX.md) — product, architecture, contracts, UI and research.
4. [Open decisions](docs/OPEN_DECISIONS.md) — resolve affected blockers.
5. [Roadmap](docs/IMPLEMENTATION_ROADMAP.md) and [original CV101 prompts](docs/reference/CV101_PROMPT_PACKS.md).
6. [Progress](PROGRESS.md) — record actual evidence.

## Proposed setup (after implementation)
Windows 64-bit, Python 3.10+ with a version actually supported by the chosen MediaPipe release. Create `.venv` with `py -3.10 -m venv .venv`; activate in PowerShell with `.venv\Scripts\Activate.ps1`. Install the verified pinned requirements once they exist; provision a licensed local model if the selected API needs it. Run pytest and the applicable benchmark before using `python -m atlas_assist.main_atlas --dry-run`. These commands are planned, not currently verified. Offline runtime does not imply offline dependency installation; provide a local wheelhouse for an air-gapped installation if required.
