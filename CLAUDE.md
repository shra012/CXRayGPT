# XRayGPT revision project: working rules

## Commits
- Never add Claude or AI co-author or attribution lines (`Co-Authored-By: Claude ...`,
  "Generated with Claude Code") to commits or PRs. Tell every subagent this.
- Stage explicit paths only. Never commit `data/`, `models_external/`, `runs/`,
  `logs/`, CSVs, arrays or weights. The local `.git/hooks/pre-push` also blocks them.
- Remote: `origin` = `git@github.com:shra012/CXRayGPT.git` (private, `main`).
  Push after milestones.

## PhysioNet data (MIMIC-CXR, MIMIC-CXR-JPG, CXR-PRO, MS-CXR)
- Never print report text or row-level patient data into the conversation;
  report aggregates only. Row-level outputs go to git-ignored local files.
- Process report text with local models only, never online LLM APIs.
- Include these rules in every subagent prompt that touches the data.

## Compute
- One GPU job at a time on the RTX 3080 Ti 16 GB; monitor VRAM. CPU-only work
  may run in parallel with it if it doesn't overlap.

## Protocol
- Never tune or select anything on the test split. Test access only through
  the `xraybench` guard, which logs each access.
- Frozen documents (Experiment 1 `EVALUATION_PROTOCOL.md`, `DEVIATIONS.md`,
  `FREEZE.md`) are not edited. Log changes as dated amendments or deviations.
- Progress tracker: `experiments/PROGRESS.md`. Old commit hashes:
  `experiments/COMMIT_MAP.md`.
