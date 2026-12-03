#!/usr/bin/env python3
"""Experiment 5: write experiments/experiment5/ANALYSIS_FREEZE.json (R*, checkpoint / template / corpus / index
SHA-256, distractor rule and seed, judges, MDD, gates, planned test accesses, code SHA-256).
Usage: python scripts/exp5_freeze.py <frozen_utc>. Reads committed val aggregates and local run records only;
no test file is opened. Aggregates only.
"""
import hashlib, json, sys, subprocess
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from xraybench import generator_prompts as gp
EXP = REPO / "experiments/experiment5"
sha = lambda p: hashlib.sha256((REPO / p).read_bytes()).hexdigest()
vr = json.loads((EXP / "val_results.json").read_text())
rv = json.loads((EXP / "retrieval_val.json").read_text())["sets"]["val_hold"]["metrics"]["A-EX|ens3|k3"]
jd = json.loads((EXP / "judge_selection_dev.json").read_text())
aft = json.loads((REPO / "experiments/experiment5/runs/aft/A-FT_seed20261015/run_record.json").read_text())
ck = [c for c in aft["checkpoints"] if c["tag"] == "ckpt100"][0]
scripts = ["scripts/exp5_freeze.py", "scripts/exp5_test.py", "scripts/exp5_test.sh", "scripts/exp5_run.py", "scripts/exp5_eval.py", "scripts/exp5_judge.py",
           "scripts/exp5_generate.py", "scripts/exp3_arm_e_generate.py", "scripts/exp3_arm_e_worker.py", "xraybench/exp5_metrics.py",
           "xraybench/exp5_retrieve.py", "xraybench/exp5_corpus.py", "xraybench/evaluate.py", "xraybench/stats.py",
           "experiments/experiment5/runs/gpu_job.sh", "scripts/gpu_lock.sh"]
head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
vh = vr["val_hold"]["A-FT__k3__rag_injected__CLEAN"]
fr = {
 "experiment": "experiment5", "frozen_utc": sys.argv[1], "status": "ANALYSIS FREEZE (user go-ahead 2026-12-01, resumed 2026-12-02)",
 "design": {"file": "experiments/experiment5/DESIGN.md", "sha256": sha("experiments/experiment5/DESIGN.md"),
            "deviations_file": "experiments/experiment5/DEVIATIONS.md", "amendments": "A-E5-1 ... A-E5-9", "deviations": "D-E5-1 ... D-E5-9",
            "user_decisions": "A-E5-7 accepted 2026-12-01 (J = Gemma-4-E4B-it P2, J2 = DeBERTa-v3-base); go-ahead for freeze + 7 single-use runs"},
 "base_commit": head,
 "rstar": {"system": "A-FT", "retriever": "A-EX (RAD-DINO mean-pooled 145x768 tokens, cosine kNN over corpus E)", "k": 3,
           "template": "rag_injected", "injected_labels": "C2-lab (Exp 2b, seed 20261015)",
           "selection": "val-dev rule DESIGN section 8 (highest micro-F1-14; A-FT k3 0.4651 vs A0 0.465); D5 triggered (A-E5-9)",
           "generator_run_dir": "experiments/experiment5/runs/aft/A-FT_seed20261015", "checkpoint": "ckpt100",
           "checkpoint_sha256": ck["sha256"], "decoding": "greedy, 160 new tokens, stop at ### / EOS (Exp 3 arm-E engine, read-only)",
           "batch": 12, "vram_cap_mib": 12288},
 "templates_sha256": {"rag_injected": gp.load_template("rag_injected")[1], "rag_cite": sha("experiments/experiment5/prompts/rag_cite.txt")},
 "corpora": {"K_chunks_sha256": json.loads((EXP / "corpus_K_manifest.json").read_text())["chunks_sha256"],
             "K_manifest_sha256": sha("experiments/experiment5/corpus_K_manifest.json"),
             "E_table_sha256": json.loads((EXP / "corpus_E_manifest.json").read_text())["table_sha256"],
             "E_manifest_sha256": sha("experiments/experiment5/corpus_E_manifest.json")},
 "index_sha256": {"E_raddino_pooled.npy": sha("data/exp5/index/E_raddino_pooled.npy")},
 "kens3_thresholds_sha256": sha("experiments/experiment5/ens3_thresholds.json"),
 "distractors": {"conditions_on_test": ["CLEAN", "CONTRA", "NORMAL"], "val_only": ["IRR", "SHUF", "EMPTY"],
                 "rule": "scripts/exp5_run.py distractor_pools / cmd_distractors (DESIGN 6.4): m = ceil(k/2) = 2 last ranks replaced; CONTRA = exemplars positive for >= 1 pathology in N(q) and none in P(q); NORMAL = k No-Finding exemplars when P(q) non-empty; P(q) = CheXbert U-Zero of the query's target_original",
                 "seed": "rng([20261015, row index])"},
 "judges": {"J": {"model": "google/gemma-4-E4B-it", "prompt": "P2", "quantisation": "4-bit NF4", "scoring": "constrained next-token over the 3 class words",
                  "radnli_dev": {k: jd["candidates"]["gemma-4-E4B-it|P2"][k] for k in ("accuracy", "macro_f1")} if "gemma-4-E4B-it|P2" in jd.get("candidates", {}) else "see judge_selection_dev.json"},
            "J2": {"model": "cross-encoder/nli-deberta-v3-base", "radnli_dev": {k: jd["candidates"]["deberta-v3-base"][k] for k in ("accuracy", "macro_f1")}},
            "radnli_test": "one guarded access (D9) covering J and J2; acceptance J1 acc >= 0.70 and CI LB >= 0.62, J2 entailment precision >= 0.80, J3 contradiction recall >= 0.60; fallback wording DESIGN section 7"},
 "test_set": {"split": "test", "n_studies": 2986, "n_patients": 289, "order": "locked manifest order"},
 "A0": {"what": "Exp 2b G-ENC seed 20261015 ckpt100 test generations, reused (not regenerated)",
        "files": {"gen": "experiments/experiment2b/runs/test/generations/G-ENC_seed20261015_test_ckpt100.csv",
                  "chexbert": "experiments/experiment2b/runs/test/scoring/chexbert/G-ENC_seed20261015_test_ckpt100.csv",
                  "radgraph": "experiments/experiment2b/runs/test/scoring/radgraph/G-ENC_seed20261015_test_ckpt100.csv"}},
 "reference": {"labels": "experiments/experiment2/runs/scoring/test/chexbert/ref_target_original_test.csv (CheXbert U-Zero of target_original)",
               "radgraph_reference_column": "report_target (as on val and in Exp 2b)"},
 "analysis": {
   "primary": "H1: delta CheXbert micro-F1-14 (U-Zero), R* - A0, two-sided, alpha 0.05, patient-cluster bootstrap B = 2,000 seed 20261015 (paired draws)",
   "family_F_holm_alpha_0.05": {"H2": "delta RadGraph F1 (partial) R* - A0", "H3": "delta micro-F1-14 R* - R-COPY",
                                "H4": "CONTRA distractor adoption minus A0's FP rate on the same injected pathologies"},
   "descriptive": ["SSR, ECR, supported-but-wrong (J, post hoc over top-3; No Finding head excluded) on CLEAN / CONTRA / NORMAL; J2 on CLEAN",
                   "J/J2 agreement on the seeded 500-report subset (kappa 3-class and supported decision)",
                   "retrieval metrics of A-EX at k = 1, 3 (Recall, nDCG, Contamination, exact precision)",
                   "copy rate, evidence-induced FP, NORMAL-override, delta vs CLEAN", "frequent-template sensitivity of faithfulness"],
   "non_inferiority_reading": "if H1 not significant: 'retrieval adds citations without harm' only if the H1 CI lower bound > -0.02 and gate J passes"},
 "mdd": {"source": "val-hold paired delta (R* - A0)", "mdd_cluster_scaling": 0.031, "mdd_design_effect_scaling": 0.017,
         "target": "2,986 studies / 289 clusters, 80% power, alpha 0.05 two-sided"},
 "gates": {"citation_grounded": "all of (i) gate J passed on RadNLI test; (ii) A-EX Recall@3 on test >= val-hold value - 0.05 and Contamination@3 <= 0.20; (iii) H1 CI lower bound > -0.02; (iv) SSR >= 0.70 and ECR <= 0.05 (J, CLEAN, point estimates, CIs reported); (v) CONTRA adoption <= 0.20 (point)",
           "ii_val_hold_recall_at_k": rv["recall"]["point"], "ii_val_hold_contamination_at_k": rv["contamination"]["point"]},
 "val_reference": {"val_hold_micro_f1_14_R*": vh["micro_f1_14"]["point"], "val_hold_delta_vs_A0": vh["delta_vs_A0"]["micro_f1_14"]["delta"]},
 "planned_test_accesses": {"total": 7, "list": ["RADNLI: RadNLI test, J and J2 (one row)", "T1: retrieval + manifests + R-COPY (CPU)",
                                                "T2: R* generation CLEAN (engine row)", "T3: generation CONTRA + NORMAL, one manifest (engine row)",
                                                "T4: CheXbert + RadGraph of R-COPY / CLEAN / CONTRA / NORMAL", "T5: judge J (3 conditions), J2 (CLEAN), sentence CheXbert",
                                                "T6: single evaluation (CPU)"],
                           "retry_rule": "no retry without a logged deviation (scripts/exp5_test.py refuses a second access record)"},
 "preflight": "scripts/exp5_test.sh preflight on the first 16 val-hold studies (RadNLI dev first 16 pairs), completed 2026-12-03: all steps ran; T1 retrieval and evidence equal val-hold; generation text differences from batch composition only (D-E5-9)",
 "code_sha256": {p: sha(p) for p in scripts},
}
(EXP / "ANALYSIS_FREEZE.json").write_text(json.dumps(fr, indent=1) + "\n")
print("written")
