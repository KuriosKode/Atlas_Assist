# ATLAS-Assist engineering constitution
Status: proposed baseline. MUST rules are mandatory; numerical targets remain subject to measured verification and approved protocol changes.

## Five intellectual foundations
| Work | Principle | Application |
|---|---|---|
| John Ousterhout, A Philosophy of Software Design | Reduce complexity, deep modules, information hiding, strategic programming | Camera hides ownership and locking; dispatcher hides Win32 ABI; no caller manages key-up sequences. |
| Eric S. Raymond, The Art of Unix Programming | Clarity, composition, transparency, least surprise, explicit failure | Small cohesive stages with typed contracts, independent CLI labs and machine-readable benchmark outputs. |
| John Gall, Systemantics | Evolve a working simple system, observe actual behavior | Webcam first, then landmarks, then filter, then classifier, then dry-run FSM, then controlled dispatch; no speculative infrastructure. |
| Abelson and Sussman with Julie Sussman, SICP | Abstraction barriers, composition, explicit state | Pure geometry and classifier scoring where possible; inject clocks; isolate filter/FSM state and OS side effects. |
| Designing Data-Intensive Applications | Reliability, scalability, maintainability, consistency and fault tolerance | Bounded latest-frame mailbox, explicit event identity, coherent snapshots, durable configuration and reproducible evidence. No database or distributed system merely to mimic DDIA. |

## Mandatory rules
- R01 Correctness, accessibility and safety outrank FPS; never weaken interlocks for speed.
- R02 Runtime is strictly local and CPU-only; no telemetry uploads, remote inference or automatic model downloads.
- R03 Keep interfaces smaller than implementations; no god objects or generic frameworks without evidence.
- R04 Keep experiments separate from production; classical HSV/NMS labs are learning baselines, not alternate production dependencies.
- R05 Each stage has one owner for mutable state; publish immutable-by-contract snapshots; frozen dataclasses do not freeze ndarray contents.
- R06 Capture owns camera; consumer sees latest distinct frame only. Bounded storage, no unbounded frame queue; count dropped frames.
- R07 Use monotonic clock for durations, perf_counter_ns for benchmarks; never mix clock domains. Timestamp acquisition completion, not sensor exposure, unless measured separately.
- R08 Reject stale, invalid, non-finite, missing or out-of-order observations; reset dependent state; never dispatch from stale prediction.
- R09 Distinguish intended gesture, heuristic confidence, authorized intent and actual dispatch result.
- R10 FSM is sole authorization gate for discrete actions; engagement is not an action; require release before rearming or repeating a held gesture.
- R11 Default dry-run; live injection explicitly enabled after safety checks. Independent keyboard stop and visible pause; headless mode must retain stop mechanism and state indication or refuse live mode.
- R12 Unknown focus, focus changes, invalid profiles, partial input failure, camera loss and shutdown fail closed. No elevation or UIPI bypass. Do not target secure desktop or safety-critical apps.
- R13 Recheck target HWND/PID before injection; acknowledge unavoidable focus race. Release any keys/buttons owned by the dispatcher on failure or stop; never automatically replay uncertain input.
- R14 No raw keystroke macros, shell commands or arbitrary executable launch in profiles. Allowlisted semantic actions only.
- R15 Keep queues bounded; no blocking key-hold sleep in the vision loop; report saturation and reject stale work.
- R16 Use measured performance with explicit hardware and actual unique frame counts; no duplicated frames counted as throughput.
- R17 Do not claim end-to-end user latency from processing time alone; dwell and camera/display latency separately reported.
- R18 Configuration validated, versioned, atomically replaced; corrupt files fail safe. No persistent raw camera data by default.
- R19 Record opt-in research sessions with anonymized IDs, consent, retention and reproducible manifests; no clinical efficacy claims from simulated tremor.
- R20 Every feature needs success, negative, boundary and failure tests; actual Windows hardware checks cannot be replaced by mocks.
- R21 Pin tested dependencies and model checksum; preserve licenses; no silent model substitution.
- R22 Avoid speculative concurrency, GPU, database, microservices, or extra UI libraries; profile before optimizing.
- R23 Never fabricate benchmarks, screenshots, successful injection or test outcomes. Record actual failures and uncertainties.
- R24 Changes to requirements, safety timing and evaluation protocol require ADR and approval before affected implementation.

## Completion gate
Focused diff; typed contracts; relevant tests; safety review; hardware evidence where required; updated PROGRESS.md; reproducible command and commit; no unresolved critical defect. If blocked, record blocker, not success.
