# Revision plan progress tracker

Source plan: `Experimental_Revision_Plan.docx`. Gates are sequential; current focus: Experiment 1.

Hardware: RTX 3080 Laptop 16 GB VRAM, 23 GB RAM, ~290 GB free disk (2026-10-15).
Rule: one GPU job at a time; CPU/data prep may run in parallel.

## Experiment 1 — Leakage-free cohort (IN PROGRESS)

Decisions (2026-10-15):
- Primary input condition: `one_frontal_per_study` (one frontal per study, PA > AP > AP AXIAL, lowest dicom_id tiebreak).
  Former `single_frontal_single_image_study` (99.8% AP) becomes sensitivity analysis.
- Report targets: FINDINGS/IMPRESSION from official MIMIC-CXR reports; prior/comparison and lateral-view-dependent sentences removed and logged.
- Validation: official validate + seeded 5% patient-level carve-out of official train. Official test untouched.
- Images: SHA-256 of original bytes recorded at download, stored resized to 1024 px long side.

Candidate counts (all studies with >=1 frontal): train 213,366 studies / 63,169 pts; val 1,733 / 487; test 3,041 / 289 (before carve-out and report filtering).

| Step | Status |
|---|---|
| 1. Label set / policy defined (13 CheXpert obs + No Finding, U-zero, missing-zero) | done; audit 2026-10-15 passes (experiments/experiment1/label_audit/, LABEL_DEFINITIONS.md). 0 No Finding/positive conflicts; CheXpert-NegBio kappa 0.92-0.99; radiologist subset 596 test studies (secondary reference, pending your approval) |
| 2. Manifest from official metadata/split, overlap gate | code done; extending for condition B |
| 3. Exact + near-duplicate audit | code done; needs images |
| 4. Primary input condition prespecified | done (B) |
| 5. Input-supportable report targets | code extending (lateral-view sentences); needs official reports |
| 6. Full cohort, natural val/test prevalence | pending build |
| 7. Freeze + checksum manifests | pending build |
| Downloader (reports + JPG, resumable, hash+resize) | done — scripts/download_mimic_jpg.py, 27 offline tests pass |
| PhysioNet credentials (~/.netrc) | done; direct physionet.org throttled ~15 KB/s/conn (requires Wget UA) |
| AWS route | PhysioNet access point s3://arn:aws:s3:us-east-1:724665945834:accesspoint/mimic-cxr-jpg-v2-1-0-01/mimic-cxr-jpg/2.1.0 — ~8 img/s; downloader `--s3-uri` added. NOTE: linked account is a Pluralsight sandbox (DUA risk; unlink after use) |
| Download mimic-cxr-reports.zip | done 2026-10-15 via S3; sha256 verified; 227,835 reports in data/mimic-cxr-reports |
| Report target extraction on real reports | fallback rule for headerless reports done (test targets 2,993/3,041; 51 tests pass) |
| Prior-reference removal | OPEN: current regex misses implicit temporal language — 55% of test targets still contain stable/improved/increased etc. Decision 2026-10-15: CXR-PRO approach. CXR-PRO = impressions only, so GILBERT (rajpurkarlab/gilbert) applied ourselves to findings+impression (done: report_targets/targets_v1.csv.gz; residual temporal terms test: original 87%, regex 55%, GILBERT 47%, GILBERT+regex 26%, ~0 empties); CXR-PRO downloaded via S3 (CSVs only, checksums OK). Train reproduction OK (89.5% exact, F1 0.98). CXR-PRO "expert test" file does NOT match true reports (F1 0.15 even for unedited text) -> unusable as reference. No radiologist available -> proposed automated label-preservation check instead of human audit |
| Download val+test JPGs (14,968) | done 2026-10-15: 14,968 ok, all SHA-256 verified, 3.1 GB stored |
| Train subset design + power analysis | done (scripts/make_train_subset.py, POWER_ANALYSIS.md): 93,963 studies / 27,752 pts, max prevalence dev 0.03% |
| Download train subset JPGs (93,963) | done 2026-10-15: all 108,931 images ok + SHA-256 verified (23 GB). User may unlink AWS from PhysioNet |
| dHash review queue adjudication | pending build |

## Versioning
- git repo initialised 2026-10-15 (commit 0862b54). Code/docs/configs/figures/checksums only; data, manifests, weights excluded (DUA/size).
- Environment captured: experiments/environment/ENVIRONMENT.md + frozen pip lists.

## In flight (2026-10-15)
- CheXbert label-preservation check of report-target cleaning + all-blank report characterisation (GPU, only GPU job).
- Cohort builder train-subset support + dry-run build with duplicate/near-duplicate audit (CPU).
- Pending user: MS-CXR holdout before freeze (needs MS-CXR DUA); MIMIC-IV access for age/sex.
