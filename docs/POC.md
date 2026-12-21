# Proof of concept — ATLAS-Assist
## Problem and approach
Traditional mouse and keyboard input can be difficult for people with limited motor control. ATLAS-Assist proposes a local webcam interface that translates intentional hand gestures into selected Windows actions. It combines MediaPipe landmarks, geometric features, adaptive One Euro filtering and a reliability state machine to reduce accidental activation.

## Demonstration
1. Show camera feed and local FPS; disable network access after provisioning.
2. Show tracking and five gestures with live input disabled.
3. Hold fist to arm; perform deliberate gesture; show exactly one dry-run event and cooldown. Show casual movement and tracking loss causing no action.
4. In supervised live mode, switch between Chrome, PowerPoint and VLC in harmless test content; show app-specific actions and independent stop.
5. Present actual latency distribution, confusion matrix and false-trigger count, with hardware and test protocol.

## Decision requested
Approve core 16-week research prototype and optional four-week evaluation/packaging capstone; confirm reference Windows hardware, participant consent procedures and safety requirements. No budget or clinical effectiveness is asserted. A demonstration is successful only when the specified behavior is observed; this proposal is not evidence of implementation.
