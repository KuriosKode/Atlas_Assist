# Agent operating instructions
Read rules.md, README.md, PROGRESS.md, docs/INDEX.md and docs/OPEN_DECISIONS.md first. Read the applicable PRD, architecture, contracts, test plan and exact CV101 weekly prompt before coding. Original prompt pack is preserved as historical source; conflicting proposals in this baseline require human resolution. Never silently override either.

## Execution loop
1. Inspect repository, environment, installed API and existing tests; identify week and requirement IDs.
2. State focused files, contracts, dependencies and acceptance criteria. Resolve material conflicts or mark affected work blocked.
3. Write deterministic tests for success, invalid input, boundary times, failure and shutdown before or alongside implementation.
4. Implement the smallest complete slice. No unrelated refactor. Maintain offline CPU operation and separate educational labs.
5. Run actual lint, tests and benchmarks; report platform, camera, model version and commands. Hardware tests not run remain pending.
6. Review complexity, allocations, ownership, locks, focus and cleanup. Update progress and ADRs. Never modify constitution without approval.

## Safety protocol
Use mock dispatcher in tests and dry-run during integration. Never inject real input in automated CI. Live tests require a consenting operator, harmless target app, independent stop control and explicit opt-in. No elevated process, security bypass, shell execution or unattended input. Stop on camera loss or uncertain focus. Do not retry ambiguous partial dispatch. Do not log window titles or image data unless approved for a specific local research purpose.

## AI completion report
Task/week; requirement and test IDs; files changed; decisions; dependency changes; actual commands and pass/fail/skip counts; measured FPS/latency and hardware; safety checks; remaining risks; next task. Do not claim a milestone from generated code alone.

## Initial instruction
Audit docs and environment, resolve Week 1 prerequisites, then implement only Week 1 frame inspection and deterministic tests. No full pipeline, OS injection or capstone work. Preserve the source prompt pack and document any discrepancy in OPEN_DECISIONS.md.
