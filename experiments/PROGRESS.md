# Revision plan progress tracker

Source plan: `Experimental_Revision_Plan.docx`. Gates are sequential; Experiment 1 gate PASSED 2026-10-16; Experiment 2 DONE 2026-10-25 (G-ACCESS 53/53; report `experiments/experiment2/EXPERIMENT2_REPORT.md`); next: Experiment 3 test phase.

Hardware: RTX 3080 Laptop 16 GB VRAM, 23 GB RAM, ~290 GB free disk (2026-10-15).
Rule: one GPU job at a time; CPU/data prep may run in parallel.

## Experiment 1 — Leakage-free cohort (DONE 2026-10-16; gate PASSED; cohort FROZEN)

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
| 2. Manifest from official metadata/split, overlap gate | done: locked build, patient/study/image overlap 0 |
| 3. Exact + near-duplicate audit | done: 0 exact dups; near-dup v3, 6 cross-split + 147 within-split confirmed (145 images removed), 0 pending |
| 4. Primary input condition prespecified | done (B) |
| 5. Input-supportable report targets | done: primary target_gilbert_v2_valsel (precomputed, sha-verified); sensitivity target_gilbert_v2, target_original |
| 6. Full cohort, natural val/test prevalence | done: prespecified train subset; val/test natural prevalence |
| 7. Freeze + checksum manifests | done: FREEZE.md, EVALUATION_PROTOCOL.md FROZEN, reproduced byte-identically |
| Downloader (reports + JPG, resumable, hash+resize) | done — scripts/download_mimic_jpg.py, 27 offline tests pass |
| PhysioNet credentials (~/.netrc) | done; direct physionet.org throttled ~15 KB/s/conn (requires Wget UA) |
| AWS route | PhysioNet access point s3://arn:aws:s3:us-east-1:724665945834:accesspoint/mimic-cxr-jpg-v2-1-0-01/mimic-cxr-jpg/2.1.0 — ~8 img/s; downloader `--s3-uri` added. NOTE: linked account is a Pluralsight sandbox (DUA risk; unlink after use) |
| Download mimic-cxr-reports.zip | done 2026-10-15 via S3; sha256 verified; 227,835 reports in data/mimic-cxr-reports |
| Report target extraction on real reports | fallback rule for headerless reports done (test targets 2,993/3,041; 51 tests pass) |
| Prior-reference removal | OPEN: current regex misses implicit temporal language — 55% of test targets still contain stable/improved/increased etc. Decision 2026-10-15: CXR-PRO approach. CXR-PRO = impressions only, so GILBERT (rajpurkarlab/gilbert) applied ourselves to findings+impression (done: report_targets/targets_v1.csv.gz; residual temporal terms test: original 87%, regex 55%, GILBERT 47%, GILBERT+regex 26%, ~0 empties); CXR-PRO downloaded via S3 (CSVs only, checksums OK). Train reproduction OK (89.5% exact, F1 0.98). CXR-PRO "expert test" file does NOT match true reports (F1 0.15 even for unedited text) -> unusable as reference. No radiologist available -> proposed automated label-preservation check instead of human audit |
| Download val+test JPGs (14,968) | done 2026-10-15: 14,968 ok, all SHA-256 verified, 3.1 GB stored |
| Train subset design + power analysis | done (scripts/make_train_subset.py, POWER_ANALYSIS.md): 93,963 studies / 27,752 pts, max prevalence dev 0.03% |
| Download train subset JPGs (93,963) | done 2026-10-15: all 108,931 images ok + SHA-256 verified (23 GB). User may unlink AWS from PhysioNet |
| dHash review queue adjudication | superseded by near-dup v3 (0 cross-split manual pairs) |

## Versioning
- git repo initialised 2026-10-15 (commit 9115d45). Code/docs/configs/figures/checksums only; data, manifests, weights excluded (DUA/size).
- Environment captured: experiments/environment/ENVIRONMENT.md + frozen pip lists.

## In flight (2026-10-15)
- DONE: CheXbert label-preservation check (CheXbert sha256 6550703c…, StanfordAIMI/RRG_scorers@6646433b). Test reports losing >=1 positive: regex 40.6%, GILBERT 7.8%, GILBERT+regex 17.9%; residual temporal: 60.7/47.5/27.5%. GILBERT best but creates verbless fragments (spurious positives 15%).
- DONE: all-blank studies (2,275): 88.7% explicit normal statement, 9.8% other (mostly findings outside 14 classes, e.g. hyperinflation), 1.5% non-diagnostic/technical. Not empty reports -> S2 sensitivity justified.
- DONE 2026-10-16: target_gilbert_v2 (test: residual temporal 23.8%, lost positive 1.8%, spurious 1.6%, 0 empty; kappa vs official labels 0.687 = original 0.684). ISSUE: rule iterations were selected on test aggregates (protocol violation; my prompt). Val replay done: Rule 3 not adopted on val -> RECOMMENDED PRIMARY = target_gilbert_v2_valsel (val: residual 12.8%, lost 5.0%, spurious 5.8%; test checked: 19.0/7.1/8.4); Rule-3 v2 and original = sensitivity. See experiments/experiment1/DEVIATIONS.md. Rule 3 is CheXbert-guided (circularity caveat). Peak VRAM 16.16 GB with spill -> smaller batches next time.
- DONE (commit 333960e): train-subset + optional holdout support; dry-run build: train 27,708 pts/92,748 studies, val 3,640/11,767, test 289/2,993; zero overlap; 0 exact image dups; all 107,508 hashes verified. Gate fails only on near-dup check: 64-bit dHash<=4 gives 5.86M pairs (method not discriminative; no evidence of real cross-split dups: 0 shared subjects, max SSIM 0.77).
- DONE (commit bf340ee): near-duplicate amendment v3 (multi-view kNN + bidirectional ECC NCC + band-pass NCC). Eval half: stage-1 recall 99.81%, end-to-end 99.19% (LB 99.02), hard-negative confirm 0/4,000. Dry-run passes all 20 gate checks; 78 tests pass.
- DONE 2026-10-15: MS-CXR 1.1.0 downloaded (checksums OK); holdout file holdout_ms_cxr_subjects.csv (851 subjects, sha256 4cfa0f39…). Removes 369 pts / 5,394 studies from train+val; 96 test pts stay in test. All 1,047 MS-CXR images downloaded for Exp 4.
- Pending user: MIMIC-IV access for age/sex (Exp 7; not cohort-changing).

## Session 2026-10-16 — finishing Experiment 1
Previous agents were interrupted. Status at restart:
- Near-dup v1 validation: stage 2 OK (sensitivity 99.5%, hard-negative false-confirm 0.025%), stage 1 recall 88% (< 99% target). cohort.py integration partial, 5 tests failing.
- GILBERT v2 targets built; CheXbert evaluation died at ~400k/689k texts.
Running (parallel, non-colliding):
- [CPU] near-dup stage-1 fix + cohort.py integration + MS-CXR holdout in configs + dry-run rebuild + commit.
- [GPU, only GPU job] GILBERT v2 evaluation (resumable) + recommendation.
- [docs] EVALUATION_PROTOCOL.md draft (plan step 7).
Remaining after these: user picks report-target variant -> final locked build -> freeze checksums -> Experiment 1 report table + gate sign-off.

## Decisions 2026-10-16
- Primary report target: target_gilbert_v2_valsel (user). Sensitivity: v2 with Rule 3, original targets.
- Protocol: CheXbert F1-14 = primary report metric; generated reports scored vs labels of ORIGINAL report text (user).
- Weak-label deviation rule moot: all 9 primary labels have >=188 test positives / >=95 patients in dry-run.

## Dry-run cohort (with MS-CXR holdout)
train 27,380 pts / 87,765 studies; val 3,596 / 11,218 (official 1,583 + carve-out 9,635); test 289 / 2,986.

## Locked cohort 2026-10-16 (Experiment 1 complete)
- Code commit d434b43 (configs + sensitivity_report_targets option; 80 tests pass); docs/freeze in the following commit.
- locked_cohort/: train 27,380 pts / 87,765 studies; val 3,596 / 11,218 (official 483 / 1,583 + carve-out 3,113 / 9,635); test 289 / 2,986. 20/20 gate checks pass. Manifest sha256 ed6a787c...e733.
- Independent rebuild from scratch: manifest, exclusions and 13 other outputs byte-identical; protocol.json / cohort_summary.json identical after removing output_dir / runtime fields.
- Condition-A sensitivity cohort (locked_cohort_sensitivity_single_image/): train 11,166 / 39,078; val 1,427 / 4,887; test 248 / 1,597; 99.9% AP; 20/20 gate checks pass; manifest sha256 8fe6c380...1fc2.
- Deliverables: experiments/experiment1/EXPERIMENT1_REPORT.md, FREEZE.md, EVALUATION_PROTOCOL.md (FROZEN), figures/cohort_flow.png, split_label_prevalence.png, duplicate_overlap_audit.png.
- Open for Exp 2: MDD for 9-label macro-AUROC from val inter-model correlation before any test access; train-subset escalation check (A6).

## Experiment 2 — Fair baselines and factorial ablation (DONE 2026-10-25; G-ACCESS PASSED 53/53)
Final report: `experiments/experiment2/EXPERIMENT2_REPORT.md`; aggregates `experiments/experiment2/experiment2_results_summary.json`; figures `experiments/experiment2/figures/` (forest plot; params/latency vs performance). Test results (3-seed means, 2,986 studies / 289 patients):
- P-cls (alpha 0.025): G1-cls 0.666 vs DenseNet-121 C1 0.781 macro-AUROC-9, delta -0.115, 97.5% CI [-0.128, -0.101], MDD 0.019 -> INFERIOR. Data-matched (vs C1-40): -0.105. Stable under Youden/U-Ones/S1/S2.
- P-rep (alpha 0.025): G1 0.322 vs G0b 0.259 CheXbert micro-F1-14, delta +0.062, 97.5% CI [+0.050, +0.074], MDD 0.023 -> SUPERIOR (per-seed +0.054/+0.018/+0.115). RadGraph +0.014; GREEN (B2 subset 1,011 studies) 0.180 vs 0.136, +0.044.
- Credit rule (Holm p<0.05 + 95% CI + 3/3 seeds): PASS label injection (G1-G2 +0.065; zero-shot G2+inj-G2 +0.057), projection training (C4-C3 +0.023), Q-Former trainability (C5-C4 +0.050), LoRA indirect on classifier (+0.006). FAIL image tokens (G1-G3 +0.005 [-0.004, +0.013], not detectable), LoRA report (G1-G4 +0.030, one seed negative), RAG (G5-G1 -0.066, harmful), LM supervision of proj (G4cls-C4 -0.044), frozen features vs CNN (C4-C1-40 -0.066). Data size C1 vs C1-40 +0.010 descriptive only.
- External (clean test, val-contaminated, credits nothing): released XRayGPT G0a 0.377, LLaVA-Rad 0.562 micro-F1-14 (G1 -0.055 / -0.240).
- ~159 GPU-h recorded (over 150 ceiling by B1/B2). Claims: report gain is label-prompt-driven; classifier weaker than CNNs; no grounding/RAG/clinical claims.

Earlier log (STARTED 2026-10-16):
Parallel, non-overlapping:
- [CPU] architecture + trainable-module/loss-path matrix + weight contamination audit + design draft -> experiments/experiment2/{ARCHITECTURE,CONTAMINATION,DESIGN_DRAFT}.md
- [CPU] shared evaluation harness (xraybench/metrics, stats, report_metrics, evaluate; test-access guard)
- [GPU, only GPU job] data loader (xraybench/data.py), DenseNet/ConvNeXt trainer, GPU throughput/VRAM benchmark, smoke run (val only)
Next: user decisions on design/compute -> MDD on val -> baselines x3 seeds -> XRayGPT reproduction -> ablation variants.

### Experiment 2 decisions (user, 2026-10-16)
- D1 two co-primaries at alpha 0.025 each: P-cls (system classifier vs DenseNet-121, macro-AUROC 9 labels); P-rep (system vs XRayGPT recipe retrained, CheXbert F1-14 vs target_original labels).
- D2 generators on fixed 40% patient-level prefix of train (~146 GPU-h); CNNs on full train.
- D3 generators trained with cross-fitted predicted labels in prompt.
- D4 external: LLaVA-Rad + released XRayGPT (inference only). CheXagent, MAIRA-2, legacy checkpoints excluded.
- Defaults: val checkpoint subset ~2,500; separate checkpoint per endpoint; escalation binds classifiers; 150 GPU-h ceiling.
Audit: ARCHITECTURE.md / CONTAMINATION.md / DESIGN_DRAFT.md done (LoRA cannot directly affect classifier; legacy checkpoints must be retrained).
Running: design freeze + subsets [CPU]; xrb-llm env + external weights [network]; eval harness [CPU]; data loader + GPU benchmark [GPU].
- DONE: data loader (xraybench/data.py, manifest sha check, test guard), CNN trainer, GPU benchmark (BENCHMARK.md): DenseNet-121 224 ~4.8 min/epoch, 512 ~19 min/epoch; thermal throttling ~30% sustained; smoke val macro-AUROC-9 0.768 (sanity only). 22 tests.
- CNN settings prespecified: P-cls comparator DenseNet-121 224 px; secondary ConvNeXt-T 224 + DenseNet-121 512 (3 seeds each); escalation check first.
- DONE (3002be8): DESIGN.md (17 variants, families, credit rule, 7 GPU phases ~119-151 GPU-h, gates), PROTOCOL_AMENDMENTS A11-A16 + P1-P4; subsets: generator train 40% 11,235 pts/35,106 studies, A6 50% prefix, 5 cross-fit folds, val selection 2,500. Defaults accepted: injected labels from separately trained C4-lab (cross-fitted); C1-40 kept as data-matched check.
- DONE (22d884d): eval harness, data loader, trainer, benchmark (144 tests).
- RUNNING: Phase 1 CNN (A6 check first; stops for user if triggered), GPU.
- DONE (a6c01b4): xrb-llm env (torch 2.4.1, transformers 4.44.2, peft 0.12, bnb 0.44.1; 4-bit QLoRA test OK); external weights downloaded + hashed (XRayGPT release projection, LLaVA-Rad + Vicuna-7B-v1.5); P5 external inference settings prespecified. Licences research-only: never share models_external/.
- RUNNING [CPU]: generator / feature-cache / cached-classifier / cross-fit code + G-SMOKE script (not run).
- Phase 1: A6 TRIGGERED (val macro-AUROC-9 0.8287 (50%) vs 0.8359 (100%), delta +0.0072, CI [+0.0051,+0.0093]). User 2026-10-16: do NOT escalate -> deviation D-E2-1 (experiments/experiment2/DEVIATIONS.md). Throttling: ~30% slower than benchmark.
- NEXT GPU: G-SMOKE (QLoRA speed test), then remaining Phase 1 CNN runs (C1 seeds 2-3, C1-40, C2, C1-512).
- GitHub push to git@github.com:shra012/CXRayGPT.git (private, empty) blocked by auto-mode classifier -> user to push or grant permission.
- DONE (6941c81): G-SMOKE. Cache built (train 87,765 + val 11,218, 4.6 GB). r=258 tok/s, g=28.9 tok/s (10x below design), peak 11.5 GB, loss 3.33->1.97, persistent thermal throttling at 85C. Decision: stop-and-ask.
- User 2026-10-17: approve P7 throughput fixes (bf16 inference casts, gen batch 48, train micro-batch 8x2); A17 drop C1-512. Re-costed ~140-145 GPU-h, ~7 days continuous.
- DONE: P7 equivalence PASS (bf16, batch 40; 98.39% label agreement; g=68 tok/s). Phase 1 complete (C1 0.836, C1-40 0.825, C2 0.841 val macro-AUROC-9). Phase 3 complete, G-LAB PASS (C3 0.759, C4 0.775, C4-lab 0.781, C5 0.816). Spent 9.46 GPU-h.
- STOPPED before Phase 4: projection ~163 GPU-h after R1-R3 (> 150 ceiling). Awaiting user decision.
- User 2026-10-17: fix decoding loop (active-set pruning; equivalence check before use, P8); continue Exp 2 as prespecified despite C4 < DenseNet finding.
- RUNNING [GPU]: Phase 4 G1 seed 20261015 training (~5 h), gate G-G1.
- RUNNING [CPU]: xraybench/fast_greedy.py pruned greedy decoding + tests + GPU equivalence script.
- DONE: G1 seed 20261015 trained (5.42 GPU-h, r=300 tok/s, peak 12.2 GB; G1-cls val macro-AUROC-9 0.750 < C4 0.775 < C1 0.836). G-G1 projected 162 h with HF decoding.
- DONE: P8 continuous greedy decoding PASS (99.39% agreement, 0.71 s/study, x1.49). Re-cost ~143 GPU-h <= 150 -> continue Phase 4.
- RUNNING [GPU, detached, ~68.6 GPU-h ~3 days]: Phase 4 queue (scripts/run_phase4_queue.sh, commit 1ca7837): G1 s2-3, G0b x3, G2 x3, G4 x3, G3 x3. Status: experiments/experiment2/logs/phase4_queue.status. Restart-safe (skips finished runs).
- RUNNING [CPU]: RadGraph F1 + GREEN implementations; Phase 5-7 orchestration scripts (dry-run only).
- DONE: RadGraph F1 (partial, radgraph model) + GREEN (4-bit) scorers; Phase 5-7 pipeline scripts (0293548). User 2026-10-18: P10 full-val generation for G1/G0b (R1 off, ~150 GPU-h), GREEN 4-bit, test-access counting.
- Phase 4: G1 seeds 1-3 done. Queue stopped 2026-10-18 02:02 (G1 s3 peak 14,851 MiB, 3 MiB over limit; run accepted, P11); restarted 18:48 with expandable_segments; ~16 h GPU idle lost. Now G0b seed 1.

## Experiment 3 — Causal image-use and prompt-shortcut audit (CODE BUILT 2026-10-19; CPU only)
- Decisions 2026-10-19: D1 val dev audit 500 + test confirm 1,000 (once, after Exp 2 G-ACCESS); D2 occlusion on the 164 test MS-CXR images only (883 held-out untouched); D3 primary OVR-FP G1 − G3; D5 two credentialed blinded reviewers; D6 G4 in; D7 40 GPU-h.
- DONE [CPU]: frozen audit sets (`experiments/experiment3/audit_sets/`): audit_val 500 studies / 500 patients (499 from the Exp 2 val selection subset, 1 fill); audit_test 1,000 / 288 patients incl. all 164 MS-CXR test studies (96 patients). Test read for ID/label columns + MS-CXR membership only.
- DONE [CPU]: perturbations (xraybench/perturbations.py, bit-identical P6 array path), condition plan + manifests (exp3_design.py), metrics + Holm + gate (exp3_metrics.py), review taxonomy + kappa (exp3_review.py), orchestrator scripts/run_experiment3.py (Exp 2 lock refusal, G-ACCESS + flag gate for test, 26 planned test accesses), worker scripts/exp3_worker.py, generate_reports.py --conditions (opt-in), review export/score scripts.
- DONE [CPU, val only]: val pixel stats (B/N parameters); val base conditions: FP 483 / FN 190 / COR 180 / SW 474 of 500 eligible.
- Dry run: val 61 jobs, test 58 jobs; expected 38.3 GPU-h planning (≤ 40); upper bound 41.9 (39.6 after R1+R2).
- A-E3-1 (2026-10-19, revised same day): irrelevant-region chain 1 full-image intensity-matched search -> 2 contralateral mirror within 8 grey levels -> 3 two equal-area patches within tolerance -> 4 exclude; level + intensity diff recorded; sensitivity = intensity-matched pairs. Val synthetic boxes: exclusion 54% -> 18% (pipeline 50), 34% -> 20.8% (500 MS-CXR-shaped; large 49.5%); level 2 never used. Laterality/severity extractor not built.
- Exp 2: `scripts/run_phase7_g_access.sh` (exp2_pipeline.py g-access) writes G_ACCESS.json after Phase 7 only if the log matches the 53-entry plan; not run.
- NEXT: after Exp 2 Phases 5-6: `run_experiment3.py run --phase val`; then DESIGN.md freeze (A18+), MDD, ANALYSIS_FREEZE; test phase after G-ACCESS.
- 2026-10-19 07:48: primary-pair training complete (G1 x3, G0b x3). Ablation queue running: G2 x3 -> G4 x3 -> G3 x3 (~43 GPU-h). Laptop suspend 2026-10-18/19 paused G0b s2 ~1.5 h (no loss).
- Exp 3: design + decisions (val dev 500 + test confirm 1,000; MS-CXR test-split only; two credentialed reviewers), code built (25529f0), A-E3-1 irrelevant-region fallback (abe6215; intensity-matched search first, tau 8 grey levels). Val reference labels done on CPU (8cf0012).

## Planned follow-up (user, 2026-10-21) — NOT part of Experiment 2
- Interim val finding: G1-cls val macro-AUROC-9 ~0.75 vs DenseNet C1 0.836; bottleneck = frozen general EVA ViT/Q-Former at 224 px (C5 trainable Q-Former 0.816). LoRA does not affect the classifier (G1 0.750 vs G4 0.746).
- Follow-up study (later): fuse DenseNet (CXR-trained) image features into Vicuna as extra visual tokens alongside Q-Former tokens (option C). New pre-registered design; val results already seen for classification must be declared. Experiment 2 continues exactly as registered (primaries unchanged).

## 2026-10-23 — Experiment 2 Phases 5-6 done, G-FREEZE committed (8f9ff37)
- Phase 5 (selection + full val + G2inj + G5 RAG grid/seeds + G0a/EXT checks) complete; incidents: P12 (OOM -> expandable_segments, torch>=2 only), P13 (G5 batch 8), LLaVA-Rad offline cache shim; ~21 h lost to laptop sleep 2026-10-21/22.
- Full-val primaries: P-cls G1-cls 0.749 vs C1 0.836 (delta -0.087; test MDD 0.019). P-rep G1 0.357 vs G0b 0.313 (delta +0.044; test MDD 0.023).
- Val-subset report family (3-seed CheXbert micro-F1-14): G1 0.349, G3 (labels only, no image) 0.342, G2inj 0.338, G4 0.323, G5 (RAG) 0.301, G0b 0.294, G2 0.293. Gain driven by injected labels; RAG hurts (RadGraph 0.156).
- User approved Phase 7 (one-time test). Executor being built; 53 planned accesses.

## 2026-10-23 — Experiment 2 Phase 7 (one-time test) executor built and launched
- Code 4a27441: `scripts/run_phase7_test.sh` (exp2_pipeline.py run --phase phase7_test) runs exactly the 53 frozen accesses (cache 1, C4-lab labels 3, cls inference 24, generation 23, evaluation 2); executor list == ANALYSIS_FREEZE.json entry by entry (checked before start). No automatic retry (first failure stops; restart needs --resume-approved; logged access repeated only with --rerun-access). Evaluations = 2 guarded `evaluate_predictions.py analysis` calls (all rows, co-primaries with 97.5% intervals, Holm families, credit rule, MDD flags, S1/S2/U-Ones/Youden; joint secondary families in the 2nd call). G-ACCESS runs at the end.
- Bug fixed before any test access: `train_cached_classifier.py predict-labels` never moved the C4-lab model to the GPU (would have crashed after logging access 2). Test labels now go to `runs/c4lab_labels_seed<s>_test/`; frozen label sets untouched. Generation/cache/classifier scripts now load and verify weights before logging the access.
- Val preflight PASSED (`runs/scoring/preflight/PREFLIGHT.json`, no test access): C4-lab val labels 100% identical; 24 classifier rows re-predict val (cached/G-cls bit-exact, CNN max |dp| <= 0.003, dAUROC-9 <= 2e-5); G1/G5/G0a/EXT 16-study checks OK (EXT peak 14,204 MiB smi); GREEN 4-bit loads (9.6 GB reserved) but ~10-12 s/pair -> ~50-61 GPU-h for G1/G0b x 3 (design assumed ~9 h); val analyses reproduce Phase 6 numbers.
- Estimate: generation ~24 GPU-h, GREEN ~50-61 GPU-h, other ~2 -> ~80-87 GPU-h total. Evaluations 52-53 run only after GREEN.
- Monitor: experiments/experiment2/logs/phase7_test_queue.status; failure record runs/scoring/test/phase7_failure.json.
- Phase 7 test queue RUNNING (started 2026-10-23; 133 jobs, 53 logged accesses = frozen list). Preflight on val passed. Executor commits 4a27441, 55495f0.
- B1 (user 2026-10-23): GREEN on full test set accepted (~50-61 GPU-h; Phase 7 ~80-87 GPU-h; Exp 2 over 150 GPU-h ceiling by decision). See experiments/experiment2/BUDGET_LOG.md.

## 2026-10-25 — Experiment 2 COMPLETE
- Phase 7 test queue finished; G-ACCESS passed (53/53 logged = planned; `experiments/experiment2/G_ACCESS.json`).
- Final report, summary JSON and figures written from the two frozen test evaluations only (no new test access). Headline numbers in the Experiment 2 section above.
- Next: Experiment 3 test phase (gated on G-ACCESS).

## Experiment 2b (follow-up: close gap to LLaVA-Rad) — COMPLETE 2026-11-12
- Plan (user): step 1 = stronger injected labels (ConvNeXt C2 cross-fitted OOF labels -> retrain G1, 1 seed, val-subset probe; go if dCheXbert >= +0.02 with CI excl. 0 and RadGraph not worse); step 2 = chest-X-ray image encoder (RAD-DINO / BiomedCLIP-CXR / CNN-feature fusion), designed after step 1. Validation only; test used once for a final system later.
- Status: agents stopped before any training or file output; GPU idle. Nothing to clean up.
- Next on resume: relaunch step 1 (pre-register experiments/experiment2b/DESIGN.md first) and step-2 encoder research.
- 2026-11-10 resumed (user). Step 1 pre-registered: `experiments/experiment2b/DESIGN.md` (048fa9d). G1-C2lab = G1 recipe with C2 ConvNeXt-T injected labels: 5 cross-fitted fold models (fixed 4 epochs), val labels from the existing full C2 seed 20261015. Comparator G1 seed 20261015 ckpt50 on the 2,500-study val subset. GO to 3 seeds iff dCheXbert micro-F1-14 >= +0.02 with 95% CI > 0 and dRadGraph >= 0. VAL ONLY.
- Code + tests (87000cd): `scripts/exp2b_cnn_crossfit.py`, `scripts/exp2b_step1.py`, `tests/test_exp2b_step1.py` (14 pass).
- Queue launched 2026-11-10T21:00Z (pid 3842; ~8 GPU-h). Monitor: `experiments/experiment2b/logs/step1_queue.status`. Restart (skip-if-done): `setsid nohup /home/shravan/anaconda3/bin/python3 scripts/exp2b_step1.py run > experiments/experiment2b/logs/step1_queue.out 2>&1 &`.
- Step 2 prep 2026-11-10 (CPU only, no GPU, no val metric produced): user decisions recorded in `STEP2_DESIGN_DRAFT.md` §12 (both arms G-ENC + G-FUSE, stage-1 alignment, 145 tokens, 40% generator set, probe screen first, freeze AFTER step-1 go/no-go). RAD-DINO @110cbc18 downloaded + hash-verified (`EXTERNAL_MODELS_2B.md`). Code: `xraybench/{feature_cache_2b,encoders_2b,generator_2b}.py`, `scripts/exp2b_{step2_prep,cache_features,linear_probe,train_generator,generate_reports}.py`, `tests/test_exp2b_step2.py`; Exp 2 modules untouched. Lists in `experiments/experiment2b/subsets/` (C2-comp 52,659; official-validate 1,583; remaining 1,230). Next: freeze `STEP2_DESIGN.md` after step 1, then the step-2 GPU queue.
- Classifier arm draft 2026-11-11 (CPU only, no GPU, no val metric produced; VAL ONLY, NOT PRE-REGISTERED): `experiments/experiment2b/CLASSIFIER_DESIGN_DRAFT.md`. Bar = C2 val macro-AUROC-9 0.8409 (C1 0.8361, G1-cls 0.7493). Shortlist: K-RAD (cls-only G-ENC head on RAD-DINO tokens, 40% set, fixed 10 epochs), K-ENS2 (C2+C1 logit mean, nothing fitted), K-ENS3 (C2+C1+K-RAD). Selection on the official-validate stratum, 98.33% paired patient bootstrap vs C2 / C1 / G1-cls, NI margin 0.010. Code `scripts/exp2b_classifier_arm.py`, tests `tests/test_exp2b_classifier_arm.py`. Awaiting user decisions (§8).
- 2026-11-11 **Step 1 DONE: GO** (`experiments/experiment2b/STEP1_RESULTS.md`, `step1_results.json`). On the val selection subset (2,500 studies / 798 patients), G1-C2lab ckpt100 vs G1 seed 20261015 ckpt50:
  - CheXbert micro-F1-14 0.408 vs 0.356, Δ +0.053 [0.038, 0.069];
  - RadGraph F1 0.233 vs 0.203, Δ +0.030 [0.023, 0.036];
  - U-Ones Δ +0.046.

  The gain comes from precision (0.389 → 0.522), not recall. Single seed, val only. Compute: 8.7 GPU-h of completed jobs, plus about 2.4 GPU-h lost. D-2b-1 (`experiments/experiment2b/DEVIATIONS.md`): a Windows Update NVIDIA driver 596.08 install killed the training at step about 920; it was rerun from scratch, not OOM. The 3-seed extension that GO permits is not scheduled (it needs its own pre-registration and a user go-ahead).
- 2026-11-11 **Step 2 + classifier arm PRE-REGISTERED** (`experiments/experiment2b/STEP2_DESIGN.md`, sha256 `aa94573eba4ad410f2559f85dd184fffbc6237db45af8a8bcbad7ec55d80d991`, commit e0b4ce5, committed before any step-2 GPU job).
  - Arms: G-ENC (RAD-DINO, 145 tokens) and G-FUSE (EVA 32 + C2-comp ConvNeXt 49 tokens). Labels C2-lab; G* = G1-C2lab ckpt100; L* = G3-C2lab (new).
  - Rule: S1-S5 (S1 Δ(X−L*) ≥ +0.02 with CI > 0; S2 Δ(X−G*) ≥ +0.02 with CI > 0; S3 official-validate direction; S4 RadGraph; S5 pre-gate) at 97.5% CI.
  - Classifier arm: K-RAD / K-ENS2 / K-ENS3 on official-validate, 98.33% CI, NI margin 0.010.
  - Exp 4: G-ENC, K-RAD and K-ENS3 are Exp-4-contaminated (RAD-DINO saw 752/851 MS-CXR holdout subjects); G-FUSE and K-ENS2 are clean.
- 2026-11-11T10:19Z **Step-2 queue RUNNING** (`scripts/exp2b_step2.py`; queue pid 29377; status `experiments/experiment2b/logs/step2_queue.status`; nvidia-smi logs `logs/gpu_monitor_step2_<job>.log`; 54 jobs).
  - Planned 32 GPU-h (range 30–34), ceiling 45 GPU-h (the queue stops for a user decision).
  - ETA (UTC) by stage:
    - c2comp ~10:40;
    - caches ~11:15;
    - probe/gate ~11:30;
    - smoke ~12:00;
    - train (G-ENC align + main, G-FUSE align + main, ~19 GPU-h) ~11-12 07:00;
    - generate/select/extend/score ~11-12 12:30;
    - L* G3-C2lab ~11-12 18:30;
    - classifier + summary ~11-12 19:30.
  - Restart-safe: skip-if-done, and step-2 generator runs resume from `resume_state.pt` (every 100 steps). Restart: `setsid nohup /home/shravan/anaconda3/bin/python3 scripts/exp2b_step2.py run > experiments/experiment2b/logs/step2_queue.out 2>&1 < /dev/null &`.
- 2026-11-11 **Test-run protocol DRAFT + machinery** (CPU only, written blind to step-2 val results, no test access): `experiments/experiment2b/TEST_PROTOCOL_DRAFT.md` (not frozen).
  - Branches: R* = step-2 `forward_arm` (None -> G1-C2lab); K* = classifier `k_star` (None -> G1-cls stays). G* and L* are generated on test only if R* is an image arm.
  - Exp 2 per-study test files for G1 / G0b / G0a / EXT are re-used, not regenerated. The scorer code equals the Exp 2 test commit (checked at freeze).
  - Families: F1 CheXbert R*−G1, R*−EXT; F2 RadGraph; F3 R*−G*, R*−L*; F4 K* vs G1-cls / C2 / C1. Holm within each family; B = 2000 patient-cluster bootstrap.
  - 3–12 planned test accesses depending on the branch. About 0.7–3.2 GPU-h (+3.4 if GREEN, off by default).
  - Code: `scripts/exp2b_test_run.py` (plan / freeze / run / analyze / g-access; no-retry executor) and `scripts/exp2b_test_workers.py` (guarded workers). Tests: `tests/test_exp2b_test_run.py`.
  - Before the freeze, the user decides U1–U6 (draft §11), D-2b-2 (one seed) is logged, and `TEST_PROTOCOL.md` is committed.
- 2026-11-12 **Step 2 DONE** (`experiments/experiment2b/STEP2_RESULTS.md`, `step2_results.json`, a745c5b). Val subset CheXbert micro-F1-14: G-ENC 0.486, G-FUSE 0.468, G\* 0.408, L\* 0.402. Both arms GO (S1–S5); forward arm G-ENC. Classifier K\* = K-ENS3 (official-validate 0.847 vs C2 0.840, EXCEEDS). 29.7 GPU-h. Deviations D-2b-3/4 (generation batch sizes).
- 2026-11-12 **Test protocol FROZEN** (`TEST_PROTOCOL.md` verbatim from draft, 93c7caf; `TEST_FREEZE.json`, 6ed6211). D-2b-2 (one seed) logged. Preflight passed after D-2b-5 (loader fix).
- 2026-11-12 **TEST RUN DONE** (`experiments/experiment2b/TEST_RESULTS.md`, `test_results.json`; 2,986 studies / 289 patients). CheXbert micro-F1-14: G-ENC 0.481 vs Exp 2 G1 (s20261015) 0.307 (Δ +0.174 [0.156, 0.192]) vs LLaVA-Rad 0.562 (Δ −0.081 [−0.097, −0.067]; gap was −0.240). RadGraph F1: G-ENC 0.219 vs LLaVA-Rad 0.197 (+0.022, findings-only caveat). Image path: G-ENC − L\* +0.133. Classification macro-AUROC-9: K-ENS3 0.799 vs C2 0.788 (+0.011 [0.008, 0.014]). G-ACCESS-2B: access 2 logged twice (D-2b-6), otherwise exact.
- Next: Experiment 3 on the chosen system (R\* = G-ENC, K\* = K-ENS3). Exp 4 cannot use RAD-DINO systems (MS-CXR overlap).
- 2026-11-12 **Exp 3 arm E code** (A-E3-2; CPU only, no GPU, no model output): `xraybench/exp3_arm_e{,_metrics}.py`, `scripts/exp3_arm_e_{worker,generate}.py`, `scripts/run_experiment3_arm_e.py` (also `run_experiment3.py --arm E`), `tests/test_exp3_arm_e.py`. G-ENC gets the G1 condition row incl. LO/IO (none dropped), L* the G3 row; RAD-DINO perturbed caches re-use the G1 realised edits (array path bit-identical to the Exp 2b cache path). Dry run 17 jobs/split; estimate 10.0-11.1 GPU-h (val 3.3-3.7). 11 planned arm-E test accesses (Exp 3 total 37). Next: arm-E val queue after the G1 val queue.
- 2026-11-13 **Exp 3 val audit DONE**, both arms (`experiments/experiment3/VAL_FINDINGS.md`, 2e5c205). Arm-E MDD 0.064.
- 2026-11-13 **Exp 3 ANALYSIS FREEZE** (010c9fc): `DESIGN.md` (verbatim draft at e7fe690), `ANALYSIS_FREEZE.json/.md`, `DEVIATIONS.md` D-E3-1..5 (D-E3-4: test paths at Exp 2 Phase 7 folders, bbcee90). 37 planned test accesses.
- 2026-11-14 **Exp 3 TEST AUDIT DONE** (`experiments/experiment3/TEST_RESULTS.md`; G-ACCESS-3 37/37 passed; D-E3-6 planned arm-E stop). G1: OVR-FP G1 − G3 −0.009 n.s., IDI −0.003: not image-dependent. G-ENC: OVR-FP G-ENC − L* −0.134 [−0.163, −0.105], IDI 0.159, NORM-override 0.52. Gate "visually grounded": G1 No (G-a, G-c, G-d fail); G-ENC No (G-a RE −0.08 on 64 pairs, G-d NORM-override 0.52 > 0.20; G-b, G-c pass).
- Next: Exp 3 automated taxonomy + §7.2 two-reviewer failure review (user + credentialed colleague; packets local only), then Exp 3 report.
- 2026-11-16/17 **Exp 3 step 7 prepared**: review packets exported locally (20 calibration val, 162 blinded test; D-E3-7), reviewer guide, automated taxonomy (G1 frozen; G-ENC exploratory, D-E3-8). Exp 3 report drafted (9adc4ac); §7.2 review section pending the two reviewers' forms.
- 2026-11-17/18 **Paper and slides revised** to the locked-protocol results (Google Drive, `Group3-Final-Report-Revised.docx/.pdf`, `gen-ai-final-revised.pptx`); references verified against OpenAlex/arXiv.
- 2026-11-18 **Exp 8 operational benchmark DONE** (val only; `experiments/experiment8/OPERATIONAL_RESULTS.md`, 93ebda4): full pipeline p50 8.4 s/study at batch 1, 0.64 studies/s batched, peak 11.6 GB; no abstention on blank inputs; greedy text reproduces exactly for 78.5% of studies across batch compositions.
- 2026-11-18 **Exp 4, 6, 7 designs drafted; user accepted all defaults** (`experiments/DECISIONS_EXP4_6_7.md`, 97dead4). All GPU jobs now go through `scripts/gpu_lock.sh` (one GPU job machine-wide).
- 2026-11-18/19 **External data downloaded** (`data/external/`, git-ignored, checksums verified): MIMIC-IV 3.1 patients, IU X-ray (HF mirror `ykumards/open-i`), ReXVal 1.0.0, VinDr-CXR 1.0.0 test (via PhysioNet AWS access points), CheXpert test labels (images unavailable) and CheXpert valid (Redivis; replaces CheXpert test, amendment A-E7-1b).
- 2026-11-19 **Exp 7** up to the freeze on CPU (subgroups, MDD, contamination, SSIM levels); user decisions: keep robustness L3 as breakdown point, LLaVA-Rad IU descriptive (52154c4). Val robustness sweep (~8 GPU-h) running; then freeze, then user go-ahead for 16–17 MIMIC-test + 30 external single-use accesses.
- In progress: Exp 4 (pool-dev, freeze next), Exp 6 (val runs; ReXVal gate at freeze), Exp 5 design draft.
- Pending user: Exp 3 §7.2 blinded review (two reviewers); go-ahead for each experiment's single-use runs after its freeze.
- 2026-11-27 **Exp 6 val DONE, freeze-ready (pending ReXVal + user go-ahead)** (`experiments/experiment6/VAL_FINDINGS.md`, `val_results.json`, `ANALYSIS_FREEZE_DRAFT.json`). D-cal: R = {K-ENS3 entropy, U5 disagreement} AUROC 0.872, AURC 0.341 vs B-best (K-ENS3 entropy) 0.341 (Δ −0.0007 [−0.0026, 0.0012], below the test MDD 0.0032: underpowered) and H0 0.395 (Δ −0.054). ECE 0.04, monotone. Within reference-abnormal studies AUROC 0.50. Val 15.96 GPU-h. No test / ReXVal access yet; 10 planned.
- 2026-12-02 **Exp 6 DONE** (`experiments/experiment6/EXPERIMENT6_REPORT.md`, `test_results.json`; freeze 9755822, 10/10 planned accesses, 10.2 test GPU-h, 26.1 total). ReXVal V1 τ_b 0.414 pass → E1 primary. Test (2,986; E1 0.841 vs D-cal 0.624): R AUROC 0.784, AURC 0.690; ΔAURC R−B-best −0.0025 [−0.0055, 0.0003] n.s. (pre-declared underpowered); R−H0 −0.072 (ΔAUROC +0.136). ECE 0.037 but slope 0.74 → G6-b fails; G6-a fails; gate NOT passed. Auto-draft band 14.1% coverage, E1 0.533. Low-risk errors 89% prompt copying. Frozen R to Exp 7.
- 2026-12-03 **Exp 5 DONE** (`experiments/experiment5/EXPERIMENT5_REPORT.md`, `test_results.json`, `judge_validation_test.json`; freeze 6542755, 7/7 planned accesses, 30.4 GPU-h total). R* = A-FT k3 (image-retrieved exemplars). H1 micro-F1-14 R*−A0 −0.008 [−0.018, 0.002] n.s.; H3 R*−R-COPY +0.066 (Holm rejected); H2, H4 n.s.; CONTRA adoption 0.097. Gate J fails (J entail-P 0.58; acc 0.773) → faithfulness judge-estimated: SSR 0.48, ECR 0.09, supported-but-wrong 0.21; Contamination@3 0.645. "Citation-grounded" not met.
- 2026-11-20 **Exp 3 DONE** (`experiments/experiment3/EXPERIMENT3_REPORT.md` §9, 04d2d5c): two-reviewer failure review, blinded test κ 0.509 [0.424, 0.595] < 0.60, taxonomy reported as unreliable (raw agreement 0.611; calibration κ 0.567). Adjudication of 63 disagreements optional.
- 2026-12-02 **Exp 4 DONE** (`experiments/experiment4/EXPERIMENT4_REPORT.md`, `results/experiment4/test_part_summary.json`; ab4db2c; 21/21 guard-logged accesses). Pool-confirm primary fails: ΔPG G-FUSE −0.318 [−0.358, −0.276]; K-ENS2 +0.093 but fails L-b; no system passes the localization gate. Test part descriptive: G-ENC ΔPG −0.508, RE −0.006 n.s.
- 2026-12-04 **Exp 7 DONE** (`experiments/experiment7/EXPERIMENT7.md`, `results/`; 8c854fc; G-ACCESS-7 PASS, 25 MIMIC test rows + external 1–10 per dataset). P-E7 IU G-ENC − G1 +0.067 [0.057, 0.077] success; VinDr G-ENC − G1 +0.073, G-ENC − LLaVA-Rad −0.050; robustness: LLaVA-Rad collapses at blur/resolution L2, G-ENC advantage +0.15 to +0.32; CheXpert valid excluded (D-E7-8).
- 2026-12-04 **ALL EXPERIMENTS 1–8 COMPLETE.** 165 logged MIMIC test accesses (Exp 2 53, 2b 12, 3 37, 4 21, 5 7, 6 10, 7 25), each equal to its plan. Next: paper and slides v2 (`docs/paper_v2_outline.md`).
- 2026-12-09 **A-2b-SEEDS COMPLETE** (`experiments/experiment2b/AMENDMENT_SEEDS_2026-12-04.md`; deviations D-2b-7 to D-2b-15). G-ENC and L* seeds 20261016/17 trained, A13-selected, test-frozen (per-seed `TEST_FREEZE_SEED*.json`) and run on MIMIC test, Exp 7 IU/VinDr and Exp 3 arm E. Results: `experiments/experiment2b/seeds/seeds_test_results.json`, `val_confirmation.json`, `experiments/experiment7/results/seeds3_external.json`, `results/experiment3/armE/seed2026101{6,7}/`. 3-seed means: MIMIC G-ENC − G1 +0.144 [0.130, 0.157], G-ENC − L* +0.066 [0.055, 0.076] (seed range +0.014 to +0.133); IU +0.073, VinDr +0.074; arm E 2/4 gates every seed; val confirmation rule CONFIRMED (+0.061 [0.051, 0.070]). MIMIC test accesses now 179 (164 + 13 amendment + 2 approved reruns, D-2b-6, D-2b-13); seed external log IU 8, VinDr 7 (incl. D-2b-14 rerun). Paper updated to 3-seed values (fdad2eb, cda59ee; 8 pages). Exps 4/5/6/7b/8 remain single-seed.
