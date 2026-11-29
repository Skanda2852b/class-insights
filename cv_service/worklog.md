
---
Task ID: continue-10
Agent: Main
Task: PHONE 5-second confirmation delay

Work Log:
- Temporal engine flipped labels after 2 frames (~0.2 s): PHONE showed on any glance. Added PHONE_CONFIRM_S=5.0: PHONE must win continuously 5 s before publishing; interruptions reset the clock; other labels keep 2-frame hysteresis
- Verified by simulation (flips at 5.3 s, never before; interrupted streaks never confirm) + 2 new pytest cases (37 passed)
- CV service + live camera restarted with the change

Stage Summary:
- Hold your phone pose steady for 5 seconds and the label flips to PHONE; glances no longer false-trigger

---
Task ID: continue-11
Agent: Main
Task: Gap-tolerant PHONE confirmation + live pitch readout

Work Log:
- Head-down signals flicker at the threshold (PHONE 0.6-0.9 vs calibrated ATTENTIVE 0.72), so the strict 5 s gate never completed in practice. Gaps <1 s no longer reset the confirmation clock; >1 s gaps do. Tests updated to the real contract (38 passed)
- Overlay now shows live pitch degrees next to ear/yaw for remote diagnosis
- CV + live camera restarted

Stage Summary:
- Hold head-down: flicker tolerated, PHONE confirms after ~5 s accumulated. Report the on-screen pitch number if it still won't flip

---
Task ID: continue-12
Agent: Main
Task: Behaviour accuracy hardening (MLP audit + fusion policy)

Work Log:
- Audited MLP: trained on purely synthetic cue ranges, 0.35 fusion weight, and NEVER consulted (no call site passes mlp_dist). Wiring it raw dilutes confident rules (0.62->0.53) and can empty rankings
- Fix: gated second opinion — MLP consulted only when top rule <0.6. Benchmark: ambiguous frames 47%->100%, overall 0.703->0.710, no regressions; CONFUSION/BOREDOM benchmark gaps are brow-less-synthetic artifacts, not product bugs
- Fix: fuse_and_rank now guarantees non-empty ranking (production [0] crash hazard on flat-score frames, reachable even without MLP)
- YOLO phone class/threshold sane (cls 67, conf 0.25); pitch-only path covers distant phones
- 40 pytest pass; CV + live camera restarted

Stage Summary:
- Rules stay decisive when confident; MLP only arbitrates genuinely ambiguous frames

---
Task ID: continue-15
Agent: Main
Task: SLEEP hold (exit hysteresis)

Work Log:
- SLEEP fired then flipped green on sustained closure: single flickering frames broke the state. Added exit hysteresis — leaving SLEEP now needs clearly-open eyes (closed-ratio <0.25 AND current EAR >=0.20)
- 43 pytest pass (2 new hold/exit tests); CV + camera restarted

Stage Summary:
- Close eyes: SLEEP locks and holds until you genuinely open them

---
Task ID: continue-17
Agent: Main
Task: Attire precision (apex-localized double-edge collar test)

Work Log:
- False FORMAL on informal wear: v1 accepted any symmetric V (shadows, prints, wrinkles, V-necks). v2 requires apex at neck (top-center ROI) + parallel double edges (collar band) on both sides, threshold 0.65
- Hard-negative matrix 9/9: collar FORMAL 0.95; plain/striped/vneck/wrinkled/shadow/graphic/strings/jacket all INFORMAL
- 46 pytest pass; services restarted

Stage Summary:
- Overlay attire now precise: only structured collars read FORMAL

---
Task ID: continue-18
Agent: Main
Task: Ambient-noise alarm on live monitor (display only)

Work Log:
- Replaced STT caption plan with simple mic RMS monitor per user correction (no speech text, just loudness alarm)
- Daemon thread: arecord pipe (16kHz S16 mono, no extra deps) -> RMS -> dB (0 dBFS ~= 90 dB SPL); default threshold 75 dB via --noise-threshold (65-85 range), --no-audio to disable
- Overlay: top-left live dB readout (grey/red) + centered red MORE NOISE banner when over threshold
- Cleaned up: vosk requirement reverted, 40MB model deleted
- User confirmed working live

Stage Summary:
- Make noise past 75 dB and the monitor shows MORE NOISE; quiet rooms stay clean
