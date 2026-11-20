# Experiment 4: analysis freeze (G-FREEZE-4), 2026-11-20

Frozen before any pool-confirm or test-part access. Machine-readable record:
`experiments/experiment4/ANALYSIS_FREEZE.json` (code commit and per-file SHA-256, document hashes,
manifest hashes, weights by path + SHA-256, dev settings, Holm families, planned accesses).

| Item | Frozen value |
|---|---|
| Design | `DESIGN.md` = DESIGN_DRAFT.md verbatim + decision record (D1–D12 defaults, 2026-11-18); amendments A-E4-1..3; deviations D-E4-1..4 |
| Primary endpoint | ΔPG of G-FUSE (T-phrase, gradient × activation) minus the category location prior, pool-confirm phrase units (767 units, 604 subjects); H1 ΔPG > 0; patient-cluster bootstrap B = 2,000, seed 20261015, credit when the 95 % CI excludes 0 |
| Primary MDD (pool-confirm) | 0.053 (dev patient-cluster SE scaled to 604 subjects; design a-priori value 0.067) |
| Gate (per system: G-FUSE, K-ENS2, G1) | L-a ΔPG > 0, CI excludes 0, point ≥ 0.05; L-b Recall@0.25 above prior; L-c RE > 0; L-d FF > 0; L-e descriptive; 3-seed sign rule |
| Dev settings | thresholds *t*: G-FUSE 0.2, G1 0.2, K-ENS2 0.2, C2 0.2, C1 0.4, G1-cls 0.2, C4-lab 0.2, prior 0.4, centre 0.4; category prior maps (64 × 64, hash in JSON) |
| MDD table | `results/experiment4/mdd.json` (every L / M / C contrast) |
| Reductions | R3 applied (GREEN on G-FUSE only); R1, R2 in that order if the ceiling requires |
| Accesses logged | pool-dev 18 (planned 18); pool-confirm 0; test part 0 |
| Remaining single-use runs | pool-confirm: 18 logged accesses (one queue run); test part: 21 guard-logged accesses (needs D-E4-2 worker paths first) |

Observations recorded before the freeze (`POOL_DEV_FINDINGS.md` §4): the EVA-token gradient × activation
maps peak at the image border (high-norm token pattern), and dev ΔPG of G-FUSE is −0.27. The frozen
primary method is unchanged; any additional, border-robust analysis needs a user-approved amendment
before the confirm run and stays secondary.
