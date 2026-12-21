# Critical acceptance scenarios
| ID | Given | When | Then |
|---|---|---|---|
| AC01 | camera running with 22 ms simulated consumer work | process latest frames | no duplicates, bounded buffer, measured retrieval and throughput |
| AC02 | synthetic valid landmarks | translate and uniformly scale | curls and pinch invariant within 1e-4 |
| AC03 | fixed seeded 5 Hz tremor and reference trajectory | apply One Euro | report RMSE reduction and ramp lag against approved protocol |
| AC04 | held-out labeled sessions | evaluate raw and filtered classifier | 6×6 matrix, ≥95% target, per-class precision/recall/F1 and flicker |
| AC05 | IDLE with fake clock | fist held 500 ms then released | ARMED, no action |
| AC06 | ARMED and fresh gesture | hold 80 ms then release | no event |
| AC07 | ARMED | hold action 160 ms | exactly one event, cooldown, no repeat until release |
| AC08 | candidate building | lose camera or focus | no action, reset candidate; safe re-engagement |
| AC09 | dry-run | valid intent | no SendInput calls, truthful result |
| AC10 | approved harmless target and supervised live opt-in | dispatch and stop | expected action observed; owned keys released; no replay |
| AC11 | casual 10-minute trial | observe events | zero unintended events observed; report exposure and armed/idle durations |
| AC12 | local dependencies provisioned | disable network | core runtime functions without network |
| AC13 | optional capstone recordings | replay A/B/C | identical inputs, no live injection, reproducible metrics |
| AC14 | optional bundled build | run clean offline Windows | local model/profile loaded, stop works |

No tests have been executed. Map to TEST_PLAN.md and PRD.md before implementation. Hardware-specific acceptance cannot be inferred from mocks.
