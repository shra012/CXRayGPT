# Experiment 2 budget decisions after the analysis freeze

The frozen `DESIGN.md` and `PROTOCOL_AMENDMENTS.md` are checksum-pinned by the Phase 7 executor, so budget decisions made after G-FREEZE are logged here. No protocol choice changes.

## B1 (2026-10-23): GREEN on the full test set accepted
- During the Phase 7 val preflight, GREEN-RadLlama2-7b in 4-bit (P10) measured about 10–12 s per pair (16 val pairs). GREEN for G1 and G0b × 3 seeds on the 2,986 test studies therefore costs about 50–61 GPU-h, against about 9 h in DESIGN §10.
- The user chose to run GREEN as designed: full test set, both primary models, 3 seeds. The Phase 7 total is about 80–87 GPU-h, and Experiment 2 now exceeds its 150 GPU-h ceiling (D9/P4) by user decision.
- Options declined: a patient-level subset, seed 1 only, or dropping GREEN.
