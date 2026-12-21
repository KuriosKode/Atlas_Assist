# Software architecture — modular local pipeline
```mermaid
flowchart LR
 C[Camera producer] --> M[Latest-frame mailbox]
 M --> L[Landmark extractor]
 L --> F[One Euro filter]
 F --> N[Hand normalizer]
 N --> G[Gesture classifier]
 G --> S[Reliability FSM]
 W[Foreground monitor] --> D[Dispatch safety boundary]
 S --> D
 D --> O[Win32 adapter]
 S --> U[Status UI]
 D --> U
```
## Ownership and boundaries
| Package | Deep interface | Hidden implementation |
|---|---|---|
| sensing | read_latest / process | camera backend, model API, acquisition, color conversion |
| filtering | filter / reset | adaptive cutoff, prior sample and derivative |
| geometry | extract | coordinate conventions, vectorized angles, invalid scale |
| gestures | predict / reset | threshold margins, hysteresis, ambiguous NONE |
| core | update / reset / pause | monotonic state transitions, freshness, release latch |
| os_context | get_context / stop | HWND/PID lookup, poll worker, access failure |
| dispatch | dispatch(intent, context) / stop | allowlist, native ABI, result accounting, cleanup |
| ui | render(snapshot) | HUD, controls, calibration |
| profiles | load / validate | declarative mappings and safe defaults |
| benchmarks | run / export | timings, replay, experiment manifests |

Main owns lifecycle and wiring; do not embed geometry or Win32 structs in main. Camera thread exclusively owns capture handle; foreground worker owns context polling. Pipeline consumer owns filter/classifier/FSM. Mailboxes contain at most one latest snapshot; locks cover reference exchange only. Dispatcher uses bounded work or batched input; do not sleep in hot path. UI runs on appropriate UI thread; no mutable shared arrays. Shutdown first disarms and cancels pending intent, releases owned input, stops workers, closes camera/UI. A blocked native capture cannot be assumed interruptible; document backend behavior and fail safely if stop exceeds deadline.

## State and timing
```mermaid
stateDiagram-v2
 [*] --> IDLE
 IDLE --> ARMED: deliberate fist dwell
 ARMED --> ACTUATED: fresh persistent gesture
 ACTUATED --> COOLDOWN: single event
 COOLDOWN --> ARMED: cooldown plus release
 ARMED --> IDLE: disarm or timeout
 COOLDOWN --> IDLE: safety fault
 ACTUATED --> IDLE: safety fault
```
Fist is engagement only; require release latch after engagement and before repetition. Loss immediately suppresses dispatch and resets candidate persistence/filter; proposed baseline requires fresh engagement after loss or focus change (approval required). Source capstone adds 300 ms occlusion grace; grace never authorizes stale actions. FSM uses injected monotonic time, not frame counts. Distinguish 8 s idle timeout from immediate safety suppression. Revalidate context immediately before sending; OS focus can still change during input, so report residual risk. No action on unknown/default target until explicit safe binding approved.

## Performance design
Frame throughput target 30 FPS; 33.3 ms nominal period. Measure capture wait, frame age, inference, filter, geometry/classifier, FSM, dispatch and rendering separately. Async stages overlap; do not sum their p95 values as end-to-end latency. User action latency includes 160 ms persistence (and engagement when needed), OS injection and hardware/display delay. Profile before downscaling or CLAHE; verify recognition accuracy after changes. No network, server, REST API or database needed.
