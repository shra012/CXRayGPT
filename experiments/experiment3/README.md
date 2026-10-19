# Experiment 3: causal image-use and prompt-shortcut audit

Revision plan Experiment 3. It audits whether the Experiment 2 system (G1) uses the image
or copies the injected classifier labels. It uses perturbation conditions (blank, noise,
shuffled, label-only, image-only), contradictory label injection, same-label image swaps
and MS-CXR box occlusion, all on frozen Experiment 2 checkpoints.

| File | Content |
|---|---|
| `DESIGN_DRAFT.md` | Prespecified design draft (2026-10-18). Open user decisions D1–D7 are in §17 |

Status: draft. No Experiment 3 code has been written and no Experiment 3 output exists. GPU
work starts only after Experiment 2 gate G-ACCESS. Rules inherited from the frozen
Experiment 1 protocol and from Experiment 2 `DESIGN.md` / `PROTOCOL_AMENDMENTS.md`.

Data rule: generated reports, condition manifests (study IDs) and review packets are
MIMIC-derived. They stay local and git-ignored, and are read with local tools only.
