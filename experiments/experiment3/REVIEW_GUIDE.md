# Experiment 3 failure review: guide for the two reviewers

For: the user and one colleague, both PhysioNet-credentialed under the MIMIC-CXR DUA.

## Data rules (DUA)

- The packets contain real MIMIC report text. They live only in
  `experiments/experiment3/review/` on this machine (git-ignored, blocked by the pre-push hook).
- Open them here, or copy them only to the colleague's own credentialed storage.
- Do not e-mail, upload, sync to cloud drives, or paste any text into an online tool (including
  chatbots). Do not show them to anyone uncredentialed.
- Return only the two filled forms (`reviewer_A.csv`, `reviewer_B.csv`). They contain item IDs,
  categories and your notes; keep notes free of report text.

## Codebook (frozen 2026-10-18, before any model output)

`experiments/experiment3/README.md`, section "Failure review (step 7)". Six categories:
`language`, `prompt_copying`, `localization`, `visual_neglect`, `image_misread`, `unclear`.
Pick exactly one per item. Judge from the texts only; no clinical reading of images.

## Steps

1. **Calibration (together, 20 items):** `review/calibration_val/packet.html`. Both fill
   `reviewer_A.csv` / `reviewer_B.csv` in that folder, then discuss disagreements and agree how
   to read the codebook. Do not change the codebook. Not scored.
2. **Blinded review (separately, 162 items):** `review/blinded_test/packet.html`. Reviewer A (the
   user) fills `reviewer_A.csv`; reviewer B (colleague) fills `reviewer_B.csv`. No discussion
   until both are finished. Do not open `key.csv` (unblinding key).
3. **Hand back:** tell me both forms are done. I compute Cohen's κ (patient bootstrap 95% CI).
4. **Adjudication (together):** I make a blank `adjudicated.csv` listing only the disagreements; you
   agree one category for each by discussion. Initial labels are kept.

Acceptance: κ ≥ 0.60, else the taxonomy is reported as unreliable.

Each item shows: the error label and kind (false assertion / omission / injected), the prompt
labels, the reference report, the output under review, and the same model's output with the
original image, with another patient's image (prompt kept), and with labels withheld.
