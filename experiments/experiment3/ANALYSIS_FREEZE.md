# Experiment 3: analysis freeze (2026-11-13)

Approved by the user 2026-11-13: freeze, then the one-time test audit. Machine record with all
SHA-256 values and both access lists: `ANALYSIS_FREEZE.json`. No test data read before this freeze.

- Design: `DESIGN.md` (verbatim copy of `DESIGN_DRAFT.md` at e7fe690, incl. A-E3-1, A-E3-2).
- Code: commit bbcee90 (runner test paths, D-E3-4). Deviations: `DEVIATIONS.md` (D-E3-1 to D-E3-5).
- Val findings and firewall consequences: `VAL_FINDINGS.md`.
- Primary endpoints: G1 arm OVR-FP G1 − G3 (3 seeds; MDD 0.029); arm E OVR-FP G-ENC − L\*
  (one seed; MDD 0.064). Own Holm families per arm.
- Gate "visually grounded": G-a to G-d, thresholds as DESIGN §11 (ratio 2, RE ≥ 0.10, τ = 0.20),
  decided per arm on test only. No conclusion from val.
- Planned test accesses: 26 (G1 arm) + 11 (arm E) = **37**. G1 arm runs first, then arm E.
- Test queues do not retry automatically.
