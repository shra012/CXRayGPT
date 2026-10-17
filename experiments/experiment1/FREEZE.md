# Experiment 1 freeze record

**FROZEN 2026-10-16.** Aggregates and checksums only. Row-level outputs live in the
git-ignored `locked_cohort/` and `locked_cohort_sensitivity_single_image/` and never leave
this machine (PhysioNet DUA).

## Code, environment, documents

| Item | Value |
|---|---|
| Code commit of the locked builds | `d434b43dd61164d00fb74fe7a4d026cd9b8e8ea7` (clean tracked tree at build start, recorded by each build in `protocol.json` → `code_version`) |
| Docs / protocol commit | the commit following `d434b43` (adds this file, `EXPERIMENT1_REPORT.md`, the frozen protocol and figures) |
| Environment | `experiments/environment/ENVIRONMENT.md` (`5486b93d65e25955c73d77af24b2502429bd7e7fc18a95c8ef1227d665b88a28`); `requirements_base_frozen.txt.lock` (`7cbcdf8a…de8e`), `requirements_xraygpt_frozen.txt.lock` (`92d62ce8…2946`) |
| Build command | `python scripts/build_experiment1_cohort.py build --config <config> --workers 16` (CPU only; workers do not change results) |
| Runtime | primary 78 min, condition A 32 min (16 workers) |
| Freeze record | `locked_cohort/freeze_record.json`, SHA-256 `58174aa3af77eb3c240ab42981f432651ea630c7092551d3878ac9db544842e3` (written after the build, so not listed in `locked_cohort/checksums.sha256`) |

| Document | SHA-256 |
|---|---|
| `EVALUATION_PROTOCOL.md` (FROZEN) | `e5ee350c99c282a70831ad205fda80bbb033254ba46ae20d83423e5adca3742f` |
| `DEVIATIONS.md` | `b732bceb1b83dd792034eda83b5d8e677c3e85b89ae95754ef4b7fca48afb17a` |
| `PRESPECIFIED_ANALYSES.md` | `1ac539ee435eda01861fc80d20de294f9d63a2c4a996eec8a35efe003f2e674a` |
| `near_duplicate_validation/AMENDMENT.md` | `4312cdad8da08a413e30a896e3b28c7a7dbac8430b35ff5e1e0d230121e87049` |
| `report_targets/TARGET_RULES_v2.md` | `9f9372adfaa735339f1cfc22758d4812c4f4a789dc599a2729dc6eeaf2f85607` (its "pending user approval" status line predates the lock; the decision is recorded in the protocol, section 4.2) |
| `label_audit/LABEL_DEFINITIONS.md` | `9140ec8953e39add59c915d3816dbdc86d0035328fe47f9343d3a68fee9bcc30` |
| `POWER_ANALYSIS.md` | `b17e4a0c584158b1d67fd8e35c98834a875c0afce83072dd65b500c566879ac6` |
| `cohort_config.json` (primary) | `3b6393aceed4bee4443a88462f0908e3e58fefd4dafa6609dd431734bd2ad238` |
| `cohort_config.sensitivity_single_image.json` | `75fea97877f04fa115d8c53b2516933826b346e39e9981b273408cb91ab042b2` |

## Inputs (verified by the build; local, not committed)

| Input | SHA-256 |
|---|---|
| `mimic-cxr-2.0.0-metadata.csv` | `bffbd01c24dfa84586f0eb81a90d1aacd8091e4cd6df41e257b03d6930059a0f` |
| `mimic-cxr-2.0.0-split.csv` | `1fb1d5964ca4b64af0e64d36cfc26fb12de415bffacc34530cd7d5ea312c9da8` |
| `mimic-cxr-2.0.0-chexpert.csv` | `efb1eac787b0b65fb40d8553c4d04861ea1899578c31c97844ba85c7d16ace1a` |
| `data/mimic-cxr-jpg/2.1.0/download_ledger.csv` | `8ad2447c0bb9cc368bcd05a4a7b40d8b166414b17a4b56f02d0111c29bf324f6` |
| `download_plan_B/train_subset_manifest.csv` | `e3e35c0654fdd070876733bb4ca9c215bc9628cb824495183887a83f833b294b` |
| `download_plan_B/train_subset_summary.json` | `ea9ea76a1d5dde9af5ce4be8c72ee36dd09fd6b08f06a2cfeac6616058bf03eb` |
| `holdout_ms_cxr_subjects.csv` | `4cfa0f39db8729fbd73e930d5ae0b7e6abc984305db51b756c73dc545cf63e8d` |
| `report_targets/targets_v2_valsel.csv.gz` (primary target) | `6e0793ddd4d4e2e0bb0f67735b6c0fa81aff16ad18e7ba54d9c5c1e2ae645fe1` |
| `report_targets/targets_v2.csv.gz` (sensitivity) | `edabf52c73108efaf5f8046a1c4a7c0be691e47664f57b5b835651cacc9fee99` |
| `report_targets/targets_v1.csv.gz` (sensitivity, `target_original`) | `921513abf632bb281503b73d0d48f4690d81321901657f44698196bb12d887e6` |
| `near_duplicate_validation/near_duplicate_validation.json` (v3) | `cfc4c184cb04e67d7111a671f021e52ba313dafdccf1de7020deb74c4242119b` |
| Images | 102,114 stored files verified against the ledger's `sha256_stored`; exact-duplicate key = ledger `sha256_original` |
| Reports | `mimic-cxr-reports.zip` (MIMIC-CXR 2.1.0), SHA-256 verified at download; 227,835 reports |

The three target files also match `report_targets/checksums.sha256`.

## Outputs: primary cohort `locked_cohort/` (condition B)

`completion_gate_passed: true`, 20/20 gate checks. 101,969 studies = images, 31,265
patients. `checksums.sha256` itself: `3e7c354f8d67deeb65343986d550c938d479b2067997eaf964d4303c554b18da`.

| File | SHA-256 |
|---|---|
| `manifest.csv` | `ed6a787cd3bd20c48b2b2a42800ed6b19ebfc4aa6cdd99ea244b8def9d95e733` |
| `exclusions.csv` | `b5514659c49a1663d6a6fc30a7c6e34b457b966ea62aef24260649edbd3fa903` |
| `data_dictionary.json` | `693b12fd122c398d298e541fb4d94d432cf3c3616ae65704b4435724f4b21db1` |
| `protocol.json` | `b8197a4dad51dc8612974cab1a004a149a0bfd3612b1af1b31504c3f84cfdbea` |
| `cohort_summary.json` | `0be4b7c430c71f1648d5d46c77f3712ab472f058cce9fd531c8ac0f7198126db` |
| `near_duplicate_review.csv` | `a92d35e32cf7321d5322b9a0173dcdcc504b8156893840e3b4bbc5fe29518247` |
| `duplicate_audit.csv` | `d22676c5714324e3863315bf5d041a7aed2dec20aad8acdfe1f61f4ea6db1ebf` |
| `report_hash_duplicate_groups.csv` | `66ada1184118f9f531f292868bb8a4d9271ce5144096abb884f5b410fbf90c5d` |
| `removed_report_sentences.csv` | `8ec2f15fd01d67d2a1d0e17eab703242d4c473fc6eb6fc11e59e84cefb6f8208` |
| `label_prevalence.csv` | `abd2756a0e14635d06e75e082c5f3777b1dd17035731128605059e92fbbd1436` |
| `label_overlap_counts.csv` | `3ff3dc6d30d081de29fa7848adab39684beb6b0f2e43de6375df9378416c96a5` |
| `carveout_prevalence_comparison.csv` | `42b43f2257f518f76f6efe1ba754d67fe23c800bf431ca2f2084302444c6f217` |
| `holdout_prevalence_shift.csv` | `490007fae454a4c0339a2bb2c885f68a40a916f207fc73b8cf010d881fc6cd27` |
| `val_carveout_patients.csv` | `d97630cafcde293b0f60e4b3dc85ad02e608a1292a3011efb4ca83e67c55fea4` |
| `figures/cohort_flow.png` (also committed in `figures/`) | `a90693691aa561cf581f09016cca0b739e4d608c6d27fc05b0defd03b5897705` |
| `figures/split_label_prevalence.png` (also committed) | `9bbe78fcbcd851c50db98df14561bd13914d1a182782783a64e940134e7abfc6` |
| `figures/duplicate_overlap_audit.png` (also committed) | `efe2f9dfd9f3709d0dd1200f8aceccb17382c2882e0ca51d3c6fd7ea408687f5` |

## Outputs: sensitivity cohort `locked_cohort_sensitivity_single_image/` (condition A)

`completion_gate_passed: true`, 20/20 gate checks. 45,562 studies = images, 12,841
patients. `checksums.sha256` itself: `2701c45cf9f68fc7da153214302e21cc9ca85d5b1495b5db643d7d391a11507b`.

| File | SHA-256 |
|---|---|
| `manifest.csv` | `8fe6c380558da2ea12f569cb2c40bccb7ed066e9c035e3baf4c33f4f21ba1fc2` |
| `exclusions.csv` | `95c4f9c0289c10a7d67c2c481b4256cbeca2063af5bee458d0481f957e09cee8` |
| `protocol.json` | `4827bf8ecf934733af0ae627c0989f818fc69e3e5f61c25e94d4fab9c1c11770` |
| `cohort_summary.json` | `2c963708cd366844a3df162d9fd2f5a267f4aa8d5fce441a0c6945255c8114b8` |

## Reproducibility check (plan gate "the cohort can be recreated exactly")

A second, independent build of the primary config from scratch (same code commit and
inputs; only `output_dir` changed, to a scratch directory; fresh feature cache; 16
workers) was compared file by file with `locked_cohort/`:

- 17 output files compared; **15 byte-identical**, including `manifest.csv`,
  `exclusions.csv`, `near_duplicate_review.csv`, `removed_report_sentences.csv`,
  `data_dictionary.json` and the three figures.
- `protocol.json` differs only in `output_dir` (repro SHA-256 `ebae9047…9da5`);
  without it, both builds have canonical-JSON SHA-256
  `af86a54e26be55a959c0059d6f3abb917af3660baab9300d1e2a8e6ff5dffc3f`.
- `cohort_summary.json` differs only in `runtime_seconds` and `peak_memory_mb` (repro
  SHA-256 `f668064a…e26a`); without them, both have canonical-JSON SHA-256
  `a5901ed892309bccc4f0ab39a0a06f52c3ec4c307e14a7faa01900ddcdd135dc`.
- Result: **reproduced**. The scratch copy was deleted after the comparison.

## Verifying later

```bash
cd experiments/experiment1/locked_cohort && sha256sum -c checksums.sha256
sha256sum manifest.csv freeze_record.json ../EVALUATION_PROTOCOL.md ../DEVIATIONS.md
```

The hashes must match the tables above. Any change after this freeze is an amendment
(before the affected test evaluation) or a deviation (after it); see protocol section 9.
